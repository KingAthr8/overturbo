# Overturbo – Workspace & Agent Instructions

## 1. Environment & Tools
- Repo root: `C:\overturbo`
- Always run Python via the project virtualenv: `.\.venv\Scripts\python.exe` (never global Python).
- Available local tools: `pytest`, `playwright` + Chromium (`pytest-playwright`, marker `ui_e2e`), `node` (`node --check` for JS syntax), `ffmpeg`, `cv2`.
- Live defaults: `OVERTURBO_COMPOSITOR=cv2` (`[Compositor-CV2]`) and `h264_qsv` (`[enc=h264_qsv]`) unless explicitly testing fallbacks.

## 2. Hard Guardrails (NEVER violate without explicit user approval)
- **Do NOT modify:** `blender/`, `assets/actions_stylized/`, `config/engine/action_library.json`.
- **`CATALOG_SHA` must remain `75bf2217fac8`** (verify after any asset/config change).
- **Never overwrite `matchday/`** during tests or experiments.
- Put ALL test timelines, temporary renders, verification sheets, and Playwright screenshots strictly under `C:\overturbo\scratch\<topic>\` (`scratch/` is gitignored).
- Never make live paid/external API calls (Sportmonks, ElevenLabs) in automated tests unless explicitly requested.

## 3. Architecture & Single Source of Truth (SSOT)
- `camera_3d.py` is the SSOT for 3D projection and camera anchors — do not reintroduce hand-tweaked 2D pixel hacks where 3D projection exists.
- Active defense system is `defender_matchups` (`engine/pipeline/resolvers/defender_matchup.py`) + `defense_behavior.py`. Do **not** build new logic into the legacy unused `defense_directives` / `proDefenseDirectives` path.
- Always use ball `ground_y` (fallback `y`) for ground-plane tracking, defensive chain shifting, and `face-the-ball` views — never raw elevated screen `y` from crosses/headers.
- Keep `_FORBIDDEN_AUTONOMOUS_ACTIONS` enforced for autonomous defense modes (`tackle`/`slide_tackle`/`get_tackled` only for explicit `slide_tackle_*` matchup modes).
- Filter internal placeholder IDs (e.g. `ghost_player`) out of UI dropdowns and payloads.

## 4. Testing, Verification & Git Discipline
- Never silently weaken, delete, or rewrite existing `pytest` assertions to make a test pass. If an existing contract conflicts with a deliberate behavior change, report it explicitly.
- After UI changes in `api/index.html` or `api/static/*.js`, run `tests/test_ui_playwright.py` (0 console/page errors) and syntax checks.
- Do **not** run `git push`, `git reset --hard`, or switch branches unless explicitly instructed.
- Keep commits small, focused, and leave `git status -s` clean after finishing a task.
- Report results concisely and candidly: exact `file:line` references, real `pytest` counts, measured metrics, and honest visual/edge-case flaws.
