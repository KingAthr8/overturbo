import sys
from pathlib import Path
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "engine") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "engine"))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.path_resolver import load_paths_config
from pipeline.core.background import resolve_background
from pipeline.core.pitch import Pitch


@pytest.fixture(scope="session")
def project_root() -> Path:
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def paths_cfg(project_root: Path) -> dict:
    cfg = load_paths_config(project_root / "config" / "paths_config.json")
    cfg.setdefault("project_root", project_root)
    cfg.setdefault("assets_root", project_root / "assets")
    cfg.setdefault("config_root", project_root / "config")
    return cfg


@pytest.fixture(scope="session")
def bg_ctx_front(paths_cfg: dict) -> dict:
    ctx = resolve_background({"view_id": "front_view", "original_view_id": "home_goal_view"}, paths_cfg)
    ctx["paths_cfg"] = paths_cfg
    ctx["player_scale"] = 1.0
    return ctx


@pytest.fixture(scope="session")
def pitch_front(bg_ctx_front: dict) -> Pitch:
    return Pitch(bg_ctx=bg_ctx_front)


@pytest.fixture(scope="session")
def bg_ctx_side_home(paths_cfg: dict) -> dict:
    ctx = resolve_background({"view_id": "side_view", "original_view_id": "side_view", "goal_side": "home"}, paths_cfg)
    ctx["paths_cfg"] = paths_cfg
    ctx["player_scale"] = 1.0
    return ctx


@pytest.fixture(scope="session")
def pitch_side_home(bg_ctx_side_home: dict) -> Pitch:
    return Pitch(bg_ctx=bg_ctx_side_home)


@pytest.fixture(scope="session")
def bg_ctx_side_away(paths_cfg: dict) -> dict:
    ctx = resolve_background({"view_id": "side_view", "original_view_id": "side_view", "goal_side": "away"}, paths_cfg)
    ctx["paths_cfg"] = paths_cfg
    ctx["player_scale"] = 1.0
    return ctx


@pytest.fixture(scope="session")
def pitch_side_away(bg_ctx_side_away: dict) -> Pitch:
    return Pitch(bg_ctx=bg_ctx_side_away)
