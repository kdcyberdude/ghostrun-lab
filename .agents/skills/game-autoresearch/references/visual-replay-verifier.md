# Visual Replay Verifier ("Replay Built for All")

Build a **game-native, real-asset local HTML5 Canvas visual replay verifier**
in **parallel** with the simulator right after decompilation (or environment
setup). Its sole purpose is **fast, faithful visual verification and debugging**
— catching simulator parity bugs, mapgen/footprint errors, missing sprites, and
RL reward hacks that scalar curves hide.

---

## 1. Parallel Subagent Fan-Out (Start Immediately After Decompilation)

Do **not** wait until training finishes to build the visual verifier. As soon
as Phase 1A extracts `.game_data/` (or locates web/native assets) and freezes
the minimal replay/frame schema, **spawn parallel subagents**:

```text
Phase 1A: Local Decompile / Asset Discovery (.game_data/)
   │
   ├──► Subagent Track A (Core Sim & Parity)
   │      - <game>-defs, <game>-sim, <game>-env, <game>-py (or wrapped bridge)
   │      - Differential parity checks + scripted baseline bot
   │      - Compact deterministic .<game>replay recorder + ReplayPlayer
   │
   └──► Subagent Track B (Visual Replay Verifier — parallel)
          - Local asset extractor (scripts/extract_textures.py → .game_data/Textures/)
          - AssetManifest resolver (<game>-viewer/src/assets.rs)
          - Zero-dep local HTTP/1.1 replay server (<game>-viewer/src/main.rs)
          - Game-native HTML5 Canvas UI (web/{index.html,style.css,app.js,renderer.js,assets.js})
          - Active browser verification against real loaded replay files
```

### Shared Schema Contract Between Track A and Track B (Freeze First)
1. **Compact Replay File (`.<game>replay`):** Gzipped JSON or binary containing
   `meta` (seed, scenario, map size, outcome, policy label, sim fingerprint),
   initial world state + sparse keyframes (or deterministic command log + diffs),
   and timestamped `events` (combat, builds, objectives, RL actions).
2. **Frame Payload (`/api/frame?tick=T`):** Flat tile/terrain arrays (with layer
   hashes so unchanged static layers skip retransmission), dynamic entity list
   (id, def/tex key, position, rotation, scale, tint, HP/state), projectiles/
   effects, HUD summary, and optional `rl` debug fields (action, mask, ego-grid,
   reward).
3. **Asset Manifest (`/api/assets/manifest`):** Maps every game definition to
   its exact relative PNG path under `.game_data/Textures/`, multi-tile
   footprint `(w, h)`, linked wall/tile atlas type, directional suffixes, and
   tint metadata.

---

## 2. Standing Visual Fidelity Rules (Non-Negotiable)

1. **100% Original In-Game Assets ONLY — Zero Hand-Drawn Substitutes:**
   - Never draw bespoke Canvas circles, rectangles, or procedural vector shapes
     for units, buildings, tiles, or items that have real artwork in the local
     game install.
   - Extract real sprites locally into gitignored `.game_data/Textures/` and
     serve them over `/assets/*`.
   - Log exact resolution coverage on server boot and surface any missing
     sprites loudly. Only fall back to labeled silhouettes if the user has not
     run the local extractor yet.
   - **IP Hygiene:** Commit only `scripts/extract_textures.py`; never commit
     extracted game sprites or audio to git.
2. **Match the Game's Own Native UI Style:**
   - Mirror the game's actual visual language (debug panel chrome, palette,
     borders, typography, clickable event alerts, inspector card).
   - Keep replay controls minimal so the verifier looks and feels like an
     in-game debug/replay mode rather than a generic web dashboard.
3. **Exact 1:1 Dimensions, Alignment & Layering:**
   - Render multi-tile footprints, linked walls/conduits, rotations, and Z-order
     (terrain → floors → buildings/tiles → items → units/gear → projectiles →
     fog/roofs → HUD/RL overlays) at exact in-game coordinates.
4. **Zero-Framework Frontend + Lightweight Local Server:**
   - Use pure vanilla HTML5 Canvas + JS (`web/index.html`, `web/style.css`,
     `web/app.js`, `web/renderer.js`, `web/assets.js`) with **no React/Vite
     build pipeline** so agents iterate and auto-reload instantly.
   - Cache static terrain/tile layers onto offscreen canvases (`<0.5 ms/frame`
     redraw) and seek via an LRU keyframe cache (`<2 ms` scrubbing across
     multi-million-tick episodes).

---

## 3. Real Asset Extraction by Engine

| Engine | Local Extraction Approach | Output |
|---|---|---|
| **Unity** | `UnityPy` reading `ResourceManager.m_Container` (`globalgamemanagers` + `resources.assets`) to preserve exact `texPath` hierarchy | `.game_data/Textures/<texPath>.png` + `index.json` |
| **XNA / MonoGame (`.xnb`)** | Parallel C#/.NET decoder invoking `FNA.dll` `LzxDecoder` across CPU cores | `.game_data/Textures/<AssetName>.png` |
| **Source 2 (`.vpk`)** | `Source2Viewer-CLI` exporting textures/models/data into gitignored local asset folder | `.game_data/Textures/` + `manifest.json` |
| **Web / Godot / Java / Lua** | Unpack `.pck`/`.jar`/`.love` or point directly at the local web game's sprite folder | `.game_data/Textures/` (or direct local path) |

---

## 4. Standard Local HTTP/1.1 Server Contract (`<game>-viewer`)

Run on `http://127.0.0.1:<port>` with zero external runtime dependencies:

| Endpoint | Purpose |
|---|---|
| `GET /` & static `web/*` | Serves the HTML5 Canvas replay verifier (`Cache-Control: no-cache`) |
| `GET /api/health` | Readiness probe (`{"ok": true}`) |
| `GET /api/version` | `{boot_id, web_hash}` (hash of `web/` mtimes/sizes) for instant browser auto-reload |
| `GET /api/assets/manifest` | Resolved `AssetManifest` (sprite paths, footprints, coverage stats) |
| `GET /assets/<rel_path>` | Streams original extracted PNG sprites from `.game_data/Textures/` |
| `GET /api/replays` | Lists `.replay` files in `replays/` with cached metadata + file size |
| `POST /api/replays/load` | Loads a replay by `id`, returning `meta`, `events`, keyframes, and initial `frame` |
| `POST /api/replays/upload` | Loads any local `.replay` file via file picker or drag-and-drop |
| `POST /api/replays/generate` | Generates and loads a fresh seeded baseline replay on demand |
| `GET /api/frame?tick=T&hashes=...` | Seeks via LRU keyframe cache (`<2 ms`) and returns changed layers + entities |

### Core Verifier Controls
- **Navigation:** Cursor-anchored smooth zoom, drag-pan momentum, WASD pan, and
  click-to-inspect entity/tile state.
- **Scrubbing & Speed:** Play/pause, variable speed (`1× / 2× / 4× / 10× /
  100×`), single-step (`←`/`→`), scrubber bar with clickable event markers.
- **RL Debug Overlays:** Toggleable ego-grid, legal action mask, target/aim
  reticle, and replay switcher (Untrained / Teacher / Post-BC / Trained).

---

## 5. Active Browser Verification Gate (Mandatory)

Never mark the visual verifier done on a passing compile alone. Run this live
browser check on Track B completion and after every major sim/RL milestone:

1. Start `./target/release/<game>-viewer --port <port>` (auto-recording a
   baseline seeded replay if `replays/` is empty).
2. Open `http://127.0.0.1:<port>` in a browser (interactive or headless
   Playwright screenshot check).
3. Check console & network: **zero JS errors, zero `404`s on `/assets/*`**,
   and real extracted textures confirmed enabled.
4. Load real replay files and scrub 4 key moments (opening, mid-episode,
   crisis/combat, terminal frame), verifying:
   - 100% original sprites rendered (zero hand-drawn substitutes),
   - 1:1 multi-tile footprints, linked walls, and rotations,
   - minimal game-native HUD with zero overlaps,
   - visual state matches timeline events (catching cross-arch replay drift).
5. Pair visual checks with `scripts/audit_replays.py` to quantify action
   histograms, truncation %, aim/placement accuracy, and exploit indicators
   across unseen seeds.
