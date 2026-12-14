"""Minimal live progress page for a local Kage run (no dependencies, no internet).

usage: kage_dashboard.py [RUN_DIR] [--port 8765] [--host 127.0.0.1]
Open http://127.0.0.1:8765 . The page re-reads the run's logs every minute:
  training/power-on.jsonl (+ training/rank*/power-on.jsonl), training/metrics.jsonl.
Clear rates are pooled over windows of decisions; bands are 95% intervals (binomial, +-1.96 standard errors).
"""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import threading
import time

p = argparse.ArgumentParser()
p.add_argument('run', nargs='?', default='runs/rl/kage-local-ddp')
p.add_argument('--port', type=int, default=8765)
p.add_argument('--host', default='0.0.0.0')
p.add_argument('--window', type=float, default=8.0, help='million decisions per point')
a = p.parse_args()
RUN = Path(a.run) / 'training'
STYLES = ['fast', 'careful', 'equipped', 'explorer', 'collector', 'boss', 'attacker', 'low-attacker']
_cache = {'key': None, 'data': None}
_lock = threading.Lock()


def rows(path):
    out = []
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


def interval(c, n):
    if n <= 0:
        return None
    p_ = c / n
    se = math.sqrt(max(p_ * (1 - p_), 1e-9) / n)
    return [round(100 * p_, 1), round(100 * max(0., p_ - 1.96 * se), 1), round(100 * min(1., p_ + 1.96 * se), 1)]


def zeros(r, c):
    return [[0] * c for _ in range(r)]


def add(acc, m):
    for i, row in enumerate(m):
        for j, v in enumerate(row):
            acc[i][j] += v


def build():
    files = [RUN / 'power-on.jsonl'] + sorted(RUN.glob('rank*/power-on.jsonl'))
    key = tuple((f, f.stat().st_mtime) for f in files if f.exists()) + (
        (RUN / 'metrics.jsonl').stat().st_mtime if (RUN / 'metrics.jsonl').exists() else 0,)
    if _cache['key'] == key:
        return _cache['data']
    power = [r for f in files for r in rows(f) if 'entrance_attempts' in r]
    metrics = rows(RUN / 'metrics.jsonl')
    W = a.window * 1e6
    # time for a decision count, from the metrics rows (wall clock in the tooltips)
    mt = sorted((m['decisions'], m['time']) for m in metrics if 'time' in m)

    def when(d):
        lo, hi = 0, len(mt) - 1
        if not mt:
            return None
        while lo < hi:
            mid = (lo + hi) // 2
            if mt[mid][0] < d:
                lo = mid + 1
            else:
                hi = mid
        return mt[lo][1]

    buckets = {}
    for r in power:
        b = int(r['decisions'] // W)
        s = buckets.setdefault(b, dict(att=zeros(8, 15), clr=zeros(8, 15), reach=[0] * 15, n=0))
        add(s['att'], r['entrance_attempts'])
        add(s['clr'], r['entrance_clears'])
        if 'route_attempts_style' in r:
            add(s['att'], r['route_attempts_style'])
            add(s['clr'], r['route_clears_style'])
        elif 'route_attempts' in r:            # older rows: route tries without the style split
            for j in range(15):
                s['att'][0][j] += r['route_attempts'][j]
                s['clr'][0][j] += r['route_clears'][j]
        for st in r['power_on_transitions']:
            for j, v in enumerate(st):
                s['reach'][j] += v
        s['n'] += 1
    xs, overall, stage, best = [], [], [[] for _ in range(15)], []
    for b in sorted(buckets):
        s = buckets[b]
        d = (b + 0.5) * W
        xs.append([round(d / 1e6, 1), when(d)])
        A = [sum(s['att'][i][j] for i in range(8)) for j in range(15)]
        C = [sum(s['clr'][i][j] for i in range(8)) for j in range(15)]
        # overall = mean over stages 1..15 of each stage's clear rate (stages without tries count as 0)
        rates = [C[j] / A[j] if A[j] else 0. for j in range(15)]
        n_eff = max(1, min(A[j] for j in range(15)))
        m = sum(rates) / 15
        se = math.sqrt(max(m * (1 - m), 1e-9) / (15 * n_eff))
        overall.append([round(100 * m, 1), round(100 * max(0, m - 1.96 * se), 1), round(100 * min(1, m + 1.96 * se), 1)])
        for j in range(15):
            stage[j].append(interval(C[j], A[j]))
        reached = [j + 1 for j in range(15) if s['reach'][j] > 0]
        best.append([max(reached) if reached else 1] * 3)
    # style x stage now: the last 15 power-on rows of each rank
    recent = power[-30:]
    att, clr = zeros(8, 15), zeros(8, 15)
    dec, nclr = [0.] * 8, [0] * 8
    for r in recent:
        add(att, r['entrance_attempts'])
        add(clr, r['entrance_clears'])
        if 'route_attempts_style' in r:
            add(att, r['route_attempts_style'])
            add(clr, r['route_clears_style'])
            for i in range(8):
                dec[i] += r['route_clear_decisions_style'][i]
                nclr[i] += sum(r['route_clears_style'][i])
    grid = [[round(100 * clr[i][j] / att[i][j]) if att[i][j] else None for j in range(15)] for i in range(8)]
    ent_now = [[round(100 * sum(r['entrance_clears'][i][j] for r in recent for i in range(8)) /
                      max(1, sum(r['entrance_attempts'][i][j] for r in recent for i in range(8))))
                for j in range(15)]]
    # training health, same windows
    mb = {}
    for m in metrics:
        b = int(m['decisions'] // W)
        mb.setdefault(b, []).append(m)

    def band(key, scale=1.):
        out = []
        for b in sorted(buckets):
            v = [x[key] * scale for x in mb.get(b, []) if x.get(key) is not None]
            if not v:
                out.append(None)
                continue
            mu = sum(v) / len(v)
            sd = math.sqrt(sum((x - mu) ** 2 for x in v) / len(v))
            out.append([round(mu, 4), round(mu - sd, 4), round(mu + sd, 4)])
        return out

    last = metrics[-1] if metrics else {}
    data = dict(
        updated=time.time(), x=xs, overall=overall, stage=stage, best=best,
        sps=band('sps', 1e-3), reward=band('reward_mean', 1e3), ent=band('ent'),
        grid=grid, entrance_now=ent_now[0], styles=STYLES,
        clear_decisions=[round(dec[i] / nclr[i]) if nclr[i] else None for i in range(8)],
        head=dict(it=last.get('it'), decisions=last.get('decisions'), sps=last.get('sps'),
                  mastered=sum(1 for v in ent_now[0] if v >= 80),
                  best=best[-1][0] if best else None, time=last.get('time')))
    _cache.update(key=key, data=data)
    return data


PAGE = (Path(__file__).resolve().parent / 'kage_dashboard.html').read_text()


class H(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path.startswith('/data.json'):
            with _lock:
                body = json.dumps(build()).encode()
            kind = 'application/json'
        elif self.path in ('/', '/index.html'):
            body, kind = PAGE.encode(), 'text/html; charset=utf-8'
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header('Content-Type', kind)
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)


print(f'Kage dashboard on http://{a.host}:{a.port}  (run {RUN})', flush=True)
ThreadingHTTPServer((a.host, a.port), H).serve_forever()
