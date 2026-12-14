#!/usr/bin/env python3
"""Append-only budget & goal ledger for autonomous RL research campaigns.

Explicitly separates `spent`, `held` (reserved by active jobs), and `allocatable`
so agents neither overshoot hard caps nor panic-kill jobs by misreading held grants.
Supports both fixed-budget campaigns and target-performance campaigns with safety caps.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict


def require_non_negative(val: float, field: str) -> float:
    if not math.isfinite(val) or val < 0.0:
        raise SystemExit(f"Invalid {field}: must be a finite number >= 0 (got {val!r})")
    return val


def require_finite(val: float | None, field: str) -> float | None:
    if val is not None and not math.isfinite(val):
        raise SystemExit(f"Invalid {field}: must be a finite number (got {val!r})")
    return val


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_ledger(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Ledger not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def save_ledger(path: Path, data: Dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def summarize(data: Dict[str, Any]) -> Dict[str, Any]:
    spent_usd = sum(float(e.get("usd", 0.0)) for e in data.get("entries", []))
    spent_hours = sum(float(e.get("wall_hours", 0.0)) for e in data.get("entries", []))
    held_usd = sum(float(h.get("usd", 0.0)) for h in data.get("held", {}).values())
    held_hours = sum(float(h.get("wall_hours", 0.0)) for h in data.get("held", {}).values())

    max_usd = float(data["limits"]["max_usd"])
    max_hours = float(data["limits"]["max_wall_hours"])

    return {
        "project": data.get("project", "unknown"),
        "goal_type": data.get("goal_type", "budget"),
        "spent_usd": round(spent_usd, 4),
        "held_usd": round(held_usd, 4),
        "remaining_usd": round(max(0.0, max_usd - spent_usd), 4),
        "allocatable_usd": round(max(0.0, max_usd - spent_usd - held_usd), 4),
        "max_usd": max_usd,
        "spent_wall_hours": round(spent_hours, 4),
        "held_wall_hours": round(held_hours, 4),
        "allocatable_wall_hours": round(max(0.0, max_hours - spent_hours - held_hours), 4),
        "max_wall_hours": max_hours,
        "active_holds": list(data.get("held", {}).keys()),
        "target": data.get("target"),
        "note": "held_usd is reserved by running jobs, NOT spent yet; allocatable = max - spent - held.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Hard-enforced budget & goal ledger")
    parser.add_argument("--ledger", required=True, help="Path to budget_ledger.json")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init")
    p_init.add_argument("--project", required=True)
    p_init.add_argument("--goal-type", choices=("budget", "target"), default="budget")
    p_init.add_argument("--max-usd", type=float, required=True)
    p_init.add_argument("--max-wall-hours", type=float, required=True)
    p_init.add_argument("--target-metric", default="unseen_win_rate")
    p_init.add_argument("--target-value", type=float, default=0.80)
    p_init.add_argument("--force", action="store_true", help="Overwrite an existing ledger")

    sub.add_parser("status")

    p_check = sub.add_parser("check")
    p_check.add_argument("--planned-usd", type=float, default=0.0)
    p_check.add_argument("--planned-hours", type=float, default=0.0)

    p_hold = sub.add_parser("hold")
    p_hold.add_argument("--job", required=True)
    p_hold.add_argument("--usd", type=float, required=True)
    p_hold.add_argument("--hours", type=float, required=True)

    p_settle = sub.add_parser("settle")
    p_settle.add_argument("--job", required=True)
    p_settle.add_argument("--usd", type=float, required=True)
    p_settle.add_argument("--hours", type=float, required=True)
    p_settle.add_argument("--status", default="complete")
    p_settle.add_argument("--metric-value", type=float, default=None)
    p_settle.add_argument("--audit-passed", action="store_true")
    p_settle.add_argument("--note", default="")

    args = parser.parse_args()
    path = Path(args.ledger)

    if args.cmd == "init":
        if path.exists() and not args.force:
            print(json.dumps({"error": "ledger_already_exists", "path": str(path)}, indent=2), file=sys.stderr)
            return 5
        max_usd = require_non_negative(args.max_usd, "--max-usd")
        max_hours = require_non_negative(args.max_wall_hours, "--max-wall-hours")
        target_val = require_finite(args.target_value, "--target-value")
        data = {
            "project": args.project,
            "goal_type": args.goal_type,
            "limits": {"max_usd": max_usd, "max_wall_hours": max_hours},
            "target": (
                {"metric": args.target_metric, "value": target_val, "achieved": False}
                if args.goal_type == "target"
                else None
            ),
            "held": {},
            "entries": [],
        }
        save_ledger(path, data)
        print(json.dumps(summarize(data), indent=2))
        return 0

    data = load_ledger(path)

    if args.cmd == "status":
        print(json.dumps(summarize(data), indent=2))
        return 0

    if args.cmd == "check":
        planned_usd = require_non_negative(args.planned_usd, "--planned-usd")
        planned_hours = require_non_negative(args.planned_hours, "--planned-hours")
        s = summarize(data)
        target = s.get("target")
        if target and target.get("achieved"):
            print(json.dumps({"allowed": False, "reason": "target_already_achieved", "summary": s}, indent=2))
            return 2
        if planned_usd > s["allocatable_usd"] + 1e-9:
            print(json.dumps({"allowed": False, "reason": "exceeds_allocatable_usd", "summary": s}, indent=2))
            return 3
        if planned_hours > s["allocatable_wall_hours"] + 1e-9:
            print(json.dumps({"allowed": False, "reason": "exceeds_allocatable_wall_hours", "summary": s}, indent=2))
            return 4
        print(json.dumps({"allowed": True, "summary": s}, indent=2))
        return 0

    if args.cmd == "hold":
        hold_usd = require_non_negative(args.usd, "--usd")
        hold_hours = require_non_negative(args.hours, "--hours")
        s = summarize(data)
        if hold_usd > s["allocatable_usd"] + 1e-9 or hold_hours > s["allocatable_wall_hours"] + 1e-9:
            print(json.dumps({"error": "insufficient_allocatable_budget", "summary": s}, indent=2), file=sys.stderr)
            return 3
        data.setdefault("held", {})[args.job] = {
            "usd": hold_usd,
            "wall_hours": hold_hours,
            "held_at": now_iso(),
        }
        save_ledger(path, data)
        print(json.dumps(summarize(data), indent=2))
        return 0

    if args.cmd == "settle":
        settle_usd = require_non_negative(args.usd, "--usd")
        settle_hours = require_non_negative(args.hours, "--hours")
        metric_val = require_finite(args.metric_value, "--metric-value")
        data.setdefault("held", {}).pop(args.job, None)
        entry = {
            "job": args.job,
            "usd": settle_usd,
            "wall_hours": settle_hours,
            "status": args.status,
            "metric_value": metric_val,
            "audit_passed": bool(args.audit_passed),
            "note": args.note,
            "settled_at": now_iso(),
        }
        data.setdefault("entries", []).append(entry)
        target = data.get("target")
        if (
            target is not None
            and metric_val is not None
            and args.audit_passed
            and metric_val >= float(target["value"])
        ):
            target["achieved"] = True
            target["achieved_by"] = args.job
            target["achieved_value"] = metric_val
        save_ledger(path, data)
        print(json.dumps(summarize(data), indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
