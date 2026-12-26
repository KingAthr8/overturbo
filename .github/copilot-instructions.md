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

## 4. Dynamic Club & Roster Discovery (NO Guessing/Hardcoding)
- Never invent or hardcode club slugs or player IDs in tests or matrix scripts.
- Discover ready Bundesliga clubs dynamically by intersecting `leagues/bundesliga/*/configs/club.json` with `assets/actions_stylized/<club_id>/` (the local 18 Bundesliga clubs).
- Always filter out internal placeholder IDs (`ghost_player`, `none`, `dummy*`) when picking players from rosters or lineups.

## 5. Golden-Templates (Verified STABLE: `preflight errors == 0`, `missing_assets == []`, real GK dive/save)
Always start matrix, E2E, or regression runs from a verified Golden-Template below and vary **only** targeted fields (`home_team`/`away_team`, kits, `outcome`/`target`, `defender_matchups`, `defense_behavior_model`) — never hand-author playbooks from scratch when a Golden-Template exists:
- **`open_play`:**
  - `tests/fixtures/scenarios/open_play_flank.json` → `flank_halfspace_pass_volley`, `flank_wing_sprint_chip_header`
  - Read-only `matchday/borussia_dortmund_bayern_muenchen/docs/api_job_1798260644810554700_deadball_3act_act12_timeline.json` (`["playbook"]` with `steps = []`, `match_folder = ""` — full `deadball_3act` rebound + volley + `goal_review`)
- **`free_kick_cross` / `freekick`:**
  - `tests/fixtures/scenarios/freekick.json` → `freekick_direct_rebound_followup`, `freekick_indirect_cross_header`, `freekick_short_layoff_shot`
- **`penalty`:**
  - `tests/fixtures/scenarios/penalty.json` → `penalty_goal_low` (`target="goal_left_down"`), `penalty_goal_high`, `penalty_saved_catch`, `penalty_saved_rebound_goal`
  - **Note:** `target="goal_middle"` intentionally triggers `[GK_MIDDLE]` idle-only GK (`gk_idle` only). Always use corner targets (`goal_left_down`, `goal_right_down`, `goal_left_corner`, `goal_right_corner`) when testing GK dive/save behavior.
- **`corner`:**
  - `tests/fixtures/scenarios/corner.json` → `corner_long_header_goal`, `corner_short_cut_inside`

## 6. Hard Fail Gates (Automatic FAIL — never report PASS if any gate triggers)
1. `[COMPOSITE_SUMMARY]` has `status != "OK"` or `missing_assets != []`.
2. `preflight_audit` reports `errors > 0`, or any ball/entity segment contains negative local `t` values.
3. On any shot/goal scenario with a non-central target: `player_gk` has only `gk_idle` (no dive, jump, catch, or block action).
4. Any change in `api/index.html` or `api/static/*.js` without passing `.\.venv\Scripts\python.exe -m pytest -q tests/test_ui_playwright.py` (`0` console/page errors).

## 7. Testing, Role Split & Git Discipline
- **Role split:** Copilot runs fast `pytest`, Playwright UI, and JSON/preflight regressions against Golden-Templates; final visual video and contact-sheet sign-off stays with Antigravity / the user.
- Never silently weaken, delete, or rewrite existing `pytest` assertions to make a test pass. If an existing contract conflicts with a deliberate behavior change, report it explicitly.
- Do **not** run `git push`, `git reset --hard`, or switch branches unless explicitly instructed.
- Keep commits small, focused, and leave `git status -s` clean after finishing a task.
- Report results concisely and candidly: exact `file:line` references, real `pytest` counts, measured metrics, and honest visual/edge-case flaws.
