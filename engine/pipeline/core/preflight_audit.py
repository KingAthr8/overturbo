"""Read-only pre-flight audit for OverTurbo composite jobs, timelines, and playbooks.

Detects view snaps, ball continuity/physics kinks, static-player ball drift,
ball/GK z-order conflicts, timing gaps/overlaps, catalog SHA mismatches, and
missing sprite assets BEFORE rendering.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_ENGINE_DIR = str(Path(__file__).resolve().parents[2])
if _ENGINE_DIR not in sys.path:
    sys.path.insert(0, _ENGINE_DIR)

from pipeline.playbook_helpers import (
    CAMERA_OCTANTS,
    compute_relative_turn_view,
    get_octant_distance,
)

TURNING_ACTIONS = frozenset({
    "fakeshoot_l",
    "fakeshoot_r",
    "turn_to_run_l",
    "turn_to_run_r",
    "fast_turn_180",
    "roulette",
    "spin_to_l",
    "spin_to_r",
})


@dataclass
class Finding:
    severity: str  # "ERROR" | "WARN" | "INFO"
    code: str
    t_sec: Optional[float]
    entity: str
    message: str


@dataclass
class PreflightReport:
    catalog_sha: Optional[str] = None
    expected_catalog_sha: Optional[str] = None
    actors: List[Dict[str, str]] = field(default_factory=list)
    chains: Dict[str, List[str]] = field(default_factory=dict)
    celebration_action: Optional[str] = None
    match_summary: Optional[str] = None
    raw_comment: Optional[str] = None
    remaps_summary: Optional[str] = None
    provenance_notes: List[str] = field(default_factory=list)
    findings: List[Finding] = field(default_factory=list)

    @property
    def error_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "ERROR")

    @property
    def warn_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "WARN")

    @property
    def ok(self) -> bool:
        return self.error_count == 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "error_count": self.error_count,
            "warn_count": self.warn_count,
            "catalog_sha": self.catalog_sha,
            "expected_catalog_sha": self.expected_catalog_sha,
            "actors": self.actors,
            "chains": self.chains,
            "celebration_action": self.celebration_action,
            "provenance_notes": self.provenance_notes,
            "findings": [asdict(f) for f in self.findings],
        }

    def format_brief(self) -> str:
        status = "FAIL" if self.error_count else ("WARN" if self.warn_count else "OK")
        sha_str = self.catalog_sha or "n/a"
        if self.expected_catalog_sha:
            sha_str += f" (expect={self.expected_catalog_sha})"
        lines = [
            f"=== OverTurbo Pre-Flight Audit [{status}] (errors={self.error_count}, warns={self.warn_count}) ===",
            f"CATALOG_SHA : {sha_str}",
        ]
        if self.match_summary:
            lines.append(f"Match/Kit   : {self.match_summary}")
        if self.raw_comment:
            lines.append(f"Comment     : {self.raw_comment}")
        if self.remaps_summary:
            lines.append(f"Remaps      : {self.remaps_summary}")
        if self.actors:
            actor_s = ", ".join(
                f"{a['entity_id']}={a['club']}/{a['kit']}/{a['player']}"
                for a in self.actors[:6]
            )
            if len(self.actors) > 6:
                actor_s += f" (+{len(self.actors) - 6})"
            lines.append(f"Actors      : {actor_s}")
        if self.celebration_action:
            lines.append(f"Celebration : {self.celebration_action}")
        for note in self.provenance_notes[:2]:
            lines.append(f"Provenance  : {note}")
        for ent, items in list(self.chains.items())[:4]:
            lines.append(f"Chain [{ent}]: " + " -> ".join(items))
        if self.findings:
            lines.append("Findings:")
            for f in self.findings:
                t_lbl = f"@{f.t_sec:.3f}s" if f.t_sec is not None else "@global"
                lines.append(f"  [{f.severity:5s}] {f.code} ({f.entity} {t_lbl}): {f.message}")
        else:
            lines.append("Findings    : none")
        return "\n".join(lines)


def compute_catalog_sha(project_root: Optional[Path]) -> Optional[str]:
    if not project_root:
        return None
    lib_path = Path(project_root) / "config" / "engine" / "action_library.json"
    if not lib_path.is_file():
        return None
    raw = lib_path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()[:12]


def _layer_z(layer: Dict[str, Any]) -> float:
    pl = layer.get("placement")
    if isinstance(pl, dict) and pl.get("z_index") is not None:
        return float(pl["z_index"])
    if layer.get("z_index") is not None:
        return float(layer["z_index"])
    return 0.0


def _sample_pos(pos_keys: Sequence[Dict[str, Any]], t_query: float) -> Optional[Tuple[float, float, float]]:
    if not pos_keys:
        return None
    if t_query <= float(pos_keys[0].get("t", 0.0)):
        p = pos_keys[0]
        return float(p["x"]), float(p["y"]), float(p.get("ground_y", p["y"]))
    for i in range(len(pos_keys) - 1):
        a, b = pos_keys[i], pos_keys[i + 1]
        ta, tb = float(a.get("t", 0.0)), float(b.get("t", 0.0))
        if t_query <= tb + 1e-6:
            u = 0.0 if tb - ta < 1e-6 else max(0.0, min(1.0, (t_query - ta) / (tb - ta)))
            x = float(a["x"]) + u * (float(b["x"]) - float(a["x"]))
            y = float(a["y"]) + u * (float(b["y"]) - float(a["y"]))
            ga = float(a.get("ground_y", a["y"]))
            gb = float(b.get("ground_y", b["y"]))
            return x, y, ga + u * (gb - ga)
    p = pos_keys[-1]
    return float(p["x"]), float(p["y"]), float(p.get("ground_y", p["y"]))


def _sample_rot(rot_keys: Sequence[Dict[str, Any]], t_query: float) -> Optional[float]:
    if not rot_keys:
        return None
    if t_query <= float(rot_keys[0].get("t", 0.0)):
        return float(rot_keys[0].get("r", 0.0))
    for i in range(len(rot_keys) - 1):
        a, b = rot_keys[i], rot_keys[i + 1]
        ta, tb = float(a.get("t", 0.0)), float(b.get("t", 0.0))
        if t_query <= tb + 1e-6:
            u = 0.0 if tb - ta < 1e-6 else max(0.0, min(1.0, (t_query - ta) / (tb - ta)))
            return float(a.get("r", 0.0)) + u * (float(b.get("r", 0.0)) - float(a.get("r", 0.0)))
    return float(rot_keys[-1].get("r", 0.0))


def _edge_velocity(pos_keys: Sequence[Dict[str, Any]], at_end: bool) -> Tuple[float, float, float]:
    """Returns (vx, vy, speed) at the start or end of a pos keyframe list."""
    if len(pos_keys) < 2:
        return 0.0, 0.0, 0.0
    a, b = (pos_keys[-2], pos_keys[-1]) if at_end else (pos_keys[0], pos_keys[1])
    dt = float(b.get("t", 0.0)) - float(a.get("t", 0.0))
    if dt <= 1e-5:
        return 0.0, 0.0, 0.0
    vx = (float(b["x"]) - float(a["x"])) / dt
    vy = (float(b["y"]) - float(a["y"])) / dt
    return vx, vy, math.hypot(vx, vy)


def _rot_mod360_diff(r_prev: float, r_next: float) -> float:
    d = abs((float(r_next) - float(r_prev)) % 360.0)
    return min(d, 360.0 - d)


def _is_player_layer(layer: Dict[str, Any]) -> bool:
    ent = str(layer.get("entity_id") or "")
    kind = str((layer.get("placement") or {}).get("kind") or "")
    return bool(ent and ent != "ball" and (kind == "player_bg" or layer.get("action_id")))


def _resolve_asset_pattern(layer: Dict[str, Any]) -> Tuple[Optional[str], int]:
    src = layer.get("src") if isinstance(layer.get("src"), dict) else {}
    pattern = src.get("pattern") or src.get("png") or layer.get("png")
    start_num = int(src.get("start_number") or layer.get("start_number") or 1)
    return (str(pattern) if pattern else None), start_num


def _check_layer_asset_exists(pattern: str, start_num: int, project_root: Path) -> Tuple[bool, str]:
    p = Path(pattern)
    if not p.is_absolute():
        p = project_root / p
    if "%" in p.name:
        if not p.parent.is_dir():
            return False, str(p.parent)
        try:
            cand = p.parent / (p.name % start_num)
        except Exception:
            cand = p
        if cand.is_file():
            return True, str(cand)
        alt_ext = ".png" if cand.suffix.lower() == ".webp" else ".webp"
        if cand.with_suffix(alt_ext).is_file():
            return True, str(cand.with_suffix(alt_ext))
        return False, str(cand)
    if p.is_file():
        return True, str(p)
    return False, str(p)


def audit_scene_artifacts(
    comp_job: Dict[str, Any],
    timeline: Optional[Dict[str, Any]] = None,
    playbook: Optional[Dict[str, Any]] = None,
    project_root: Optional[Path | str] = None,
    check_assets: bool = True,
    expect_catalog_sha: Optional[str] = None,
) -> PreflightReport:
    """Runs all read-only pre-flight checks on a composite job (+ optional timeline/playbook)."""
    root = Path(project_root).resolve() if project_root else Path(__file__).resolve().parents[3]
    report = PreflightReport(
        catalog_sha=compute_catalog_sha(root),
        expected_catalog_sha=expect_catalog_sha,
    )

    # 1. Catalog SHA check
    if expect_catalog_sha and report.catalog_sha and report.catalog_sha != expect_catalog_sha[:12]:
        report.findings.append(Finding(
            severity="ERROR",
            code="CATALOG_SHA_MISMATCH",
            t_sec=None,
            entity="catalog",
            message=f"CATALOG_SHA {report.catalog_sha} != expected {expect_catalog_sha[:12]}",
        ))

    # 2. Provenance / fallbacks inspection (never invented!)
    found_prov_key = False
    has_prov_content = False
    seen_prov_keys: set[Tuple[str, str]] = set()
    remap_tags: List[str] = []

    if isinstance(playbook, dict):
        ht = playbook.get("home_team")
        at = playbook.get("away_team")
        hk = playbook.get("home_kit") or "?"
        ak = playbook.get("away_kit") or "?"
        pb_type = playbook.get("playbook_type") or playbook.get("type")
        if ht and at:
            parts_m = [f"{ht}/{hk} vs {at}/{ak}"]
            if pb_type:
                parts_m.append(f"type={pb_type}")
            if playbook.get("raw_finish_type"):
                parts_m.append(f"finish={playbook['raw_finish_type']}")
            sm_m = playbook.get("shot_metrics") if isinstance(playbook.get("shot_metrics"), dict) else {}
            if sm_m.get("distance_m"):
                parts_m.append(f"dist={sm_m['distance_m']}m")
            report.match_summary = " | ".join(parts_m)
        pb_meta = playbook.get("meta") if isinstance(playbook.get("meta"), dict) else {}
        rc = pb_meta.get("raw_comment") or playbook.get("commentary_text") or ""
        if isinstance(rc, str) and rc.strip():
            rc_s = " ".join(rc.strip().split())
            report.raw_comment = (rc_s[:107] + "...") if len(rc_s) > 110 else rc_s

    for src_name, obj in (("timeline", timeline), ("playbook", playbook), ("comp_job", comp_job)):
        if not isinstance(obj, dict):
            continue
        meta = obj.get("meta") if isinstance(obj.get("meta"), dict) else {}
        for key in ("fallbacks", "provenance"):
            has_k = (key in meta and meta.get(key) is not None) or (key in obj and obj.get(key) is not None)
            if not has_k:
                continue
            found_prov_key = True
            val = meta.get(key) if (key in meta and meta.get(key) is not None) else obj.get(key)
            if not val:
                continue
            has_prov_content = True
            report.provenance_notes.append(f"{src_name}.{key}={val}")
            if not isinstance(val, dict):
                continue
            for item in val.get("team_remapped") or []:
                if isinstance(item, dict):
                    orig = item.get("original") or item.get("requested") or "?"
                    mapp = item.get("mapped") or item.get("mapped_to") or "?"
                    sig = ("TEAM_REMAPPED", f"{item.get('role')}:{orig}->{mapp}")
                    if sig not in seen_prov_keys:
                        seen_prov_keys.add(sig)
                        remap_tags.append(f"TEAM({orig}->{mapp})")
                        report.findings.append(Finding(
                            severity="WARN",
                            code="TEAM_REMAPPED",
                            t_sec=None,
                            entity=str(item.get("role") or "team"),
                            message=f"Team umgebogen: '{orig}' -> '{mapp}'",
                        ))
            for item in val.get("player_remapped") or []:
                if isinstance(item, dict):
                    orig = item.get("original") or item.get("requested") or "?"
                    mapp = item.get("mapped") or item.get("mapped_to") or "?"
                    sig = ("PLAYER_REMAPPED", f"{item.get('role')}:{orig}->{mapp}")
                    if sig not in seen_prov_keys:
                        seen_prov_keys.add(sig)
                        remap_tags.append(f"PLAYER({item.get('role') or '?'}: {orig}->{mapp})")
                        report.findings.append(Finding(
                            severity="WARN",
                            code="PLAYER_REMAPPED",
                            t_sec=None,
                            entity=str(item.get("role") or "player"),
                            message=f"Spieler umgebogen: '{orig}' -> '{mapp}' (team={item.get('team', '?')})",
                        ))
            defaults_used = list(val.get("defaults_used") or [])
            if val.get("commentary_timeout") and "commentary_timeout" not in defaults_used:
                defaults_used.append("commentary_timeout")
            if defaults_used:
                sig = ("EVENT_DEFAULT_USED", ",".join(sorted(str(d) for d in defaults_used)))
                if sig not in seen_prov_keys:
                    seen_prov_keys.add(sig)
                    report.findings.append(Finding(
                        severity="WARN",
                        code="EVENT_DEFAULT_USED",
                        t_sec=None,
                        entity="ingest",
                        message=f"Ingest-Defaults/Fallbacks aktiv: {', '.join(str(d) for d in defaults_used)}",
                    ))
    if remap_tags:
        report.remaps_summary = ", ".join(remap_tags)
    if not found_prov_key:
        report.provenance_notes.append("meta.fallbacks/provenance nicht im Input enthalten")
    elif not has_prov_content:
        report.provenance_notes.append("clean (0 fallbacks)")

    layers = list(comp_job.get("layers") or [])
    cc = comp_job.get("celebration_closeup")
    if isinstance(cc, dict) and cc.get("action_id"):
        report.celebration_action = str(cc["action_id"])

    # Partition layers into player chains and ball segments
    players_by_ent: Dict[str, List[Dict[str, Any]]] = {}
    ball_layers: List[Dict[str, Any]] = []
    seen_actors: Dict[str, Dict[str, str]] = {}

    for layer in layers:
        ent = str(layer.get("entity_id") or "")
        if ent == "ball" or str(layer.get("name") or "").startswith("ball_"):
            ball_layers.append(layer)
            continue
        if _is_player_layer(layer):
            players_by_ent.setdefault(ent, []).append(layer)
            if ent not in seen_actors:
                seen_actors[ent] = {
                    "entity_id": ent,
                    "club": str(layer.get("club_id") or "?"),
                    "kit": str(layer.get("kit_id") or "?"),
                    "player": str(layer.get("player_id") or "?"),
                }
            act_id = str(layer.get("action_id") or "")
            if not report.celebration_action and (act_id.startswith("celebrate_") or act_id == "raise_arms"):
                report.celebration_action = act_id

    report.actors = list(seen_actors.values())
    ball_layers.sort(key=lambda l: (float(l.get("t_start", 0.0)), float(l.get("t_end", 0.0))))

    # 3. Player chain checks: VIEW_SNAP, TIMING_GAP_OR_OVERLAP, ASSET, PLAYER_STATIC_BALL_DRIFT
    for ent, p_layers in players_by_ent.items():
        p_layers.sort(key=lambda l: (float(l.get("t_start", 0.0)), float(l.get("t_end", 0.0))))
        report.chains[ent] = [
            f"{l.get('action_id', '?')}[{float(l.get('t_start', 0.0)):.2f}..{float(l.get('t_end', 0.0)):.2f}]@{l.get('view', '?')}"
            for l in p_layers
        ]

        for idx, layer in enumerate(p_layers):
            ts = float(layer.get("t_start", 0.0))
            te = float(layer.get("t_end", ts))
            act = str(layer.get("action_id") or "")
            vw = str(layer.get("view") or "")

            # Asset check
            if check_assets:
                pat, s_num = _resolve_asset_pattern(layer)
                if pat:
                    ok_asset, checked = _check_layer_asset_exists(pat, s_num, root)
                    if not ok_asset:
                        report.findings.append(Finding(
                            severity="ERROR",
                            code="MISSING_ASSET",
                            t_sec=round(ts, 3),
                            entity=ent,
                            message=f"Fehlendes Sprite-Asset fuer {act}@{vw}: {checked}",
                        ))

            # Consecutive layer checks (timing + view snap)
            if idx + 1 < len(p_layers):
                nxt = p_layers[idx + 1]
                n_ts = float(nxt.get("t_start", 0.0))
                n_act = str(nxt.get("action_id") or "")
                n_vw = str(nxt.get("view") or "")
                dt_edge = n_ts - te
                if dt_edge > 0.04:
                    report.findings.append(Finding(
                        severity="WARN",
                        code="TIMING_GAP_OR_OVERLAP",
                        t_sec=round(te, 3),
                        entity=ent,
                        message=f"Zeitluecke {dt_edge:.3f}s zwischen {act} und {n_act}",
                    ))
                elif dt_edge < -0.04:
                    sev = "ERROR" if dt_edge < -0.15 else "WARN"
                    report.findings.append(Finding(
                        severity=sev,
                        code="TIMING_GAP_OR_OVERLAP",
                        t_sec=round(n_ts, 3),
                        entity=ent,
                        message=f"Ueberlappung {abs(dt_edge):.3f}s zwischen {act} und {n_act}",
                    ))

                if vw in CAMERA_OCTANTS and n_vw in CAMERA_OCTANTS:
                    eff_exit = compute_relative_turn_view(vw, act) if act in TURNING_ACTIONS else vw
                    oct_d = get_octant_distance(eff_exit, n_vw)
                    if oct_d >= 2 and n_act not in TURNING_ACTIONS:
                        report.findings.append(Finding(
                            severity="ERROR",
                            code="VIEW_SNAP",
                            t_sec=round(n_ts, 3),
                            entity=ent,
                            message=f"Harter {oct_d * 45}-Grad-View-Snap: {act}@{vw} (exit={eff_exit}) -> {n_act}@{n_vw}",
                        ))
                    elif oct_d == 1 and (act in TURNING_ACTIONS or n_act in TURNING_ACTIONS):
                        report.findings.append(Finding(
                            severity="WARN",
                            code="VIEW_SNAP",
                            t_sec=round(n_ts, 3),
                            entity=ent,
                            message=f"45-Grad-View-Snap an Turn/Skill-Naht: {act}@{vw} (exit={eff_exit}) -> {n_act}@{n_vw}",
                        ))

            # PLAYER_STATIC_BALL_DRIFT (only for outfield pre-shot/skill/dribble actions)
            if ent != "player_gk" and not act.startswith(("celebrate_", "raise_arms", "gk_", "idle")):
                p_pos = (layer.get("anim") or {}).get("pos") or []
                if len(p_pos) >= 2:
                    p_disp = math.hypot(
                        float(p_pos[-1]["x"]) - float(p_pos[0]["x"]),
                        float(p_pos[-1]["y"]) - float(p_pos[0]["y"]),
                    )
                    if p_disp <= 1.0:
                        # Check ground ball drift during this action (only if ball starts near player)
                        b_start, b_end = None, None
                        for bl in ball_layers:
                            b_ts, b_te = float(bl.get("t_start", 0.0)), float(bl.get("t_end", 0.0))
                            if b_te < ts + 1e-4 or b_ts > te - 1e-4:
                                continue
                            b_pos = (bl.get("anim") or {}).get("pos") or []
                            s0 = _sample_pos(b_pos, max(ts, b_ts))
                            s1 = _sample_pos(b_pos, min(te, b_te))
                            if not s0 or not s1:
                                continue
                            # Stop before airborne shot flight
                            if abs(s1[2] - s1[1]) > 10.0:
                                break
                            if b_start is None:
                                if math.hypot(s0[0] - float(p_pos[0]["x"]), s0[1] - float(p_pos[0]["y"])) <= 65.0:
                                    b_start = s0
                            if b_start is not None:
                                b_end = s1
                        if b_start is not None and b_end is not None:
                            b_drift = math.hypot(b_end[0] - b_start[0], b_end[1] - b_start[1])
                            if b_drift > 20.0:
                                report.findings.append(Finding(
                                    severity="WARN",
                                    code="PLAYER_STATIC_BALL_DRIFT",
                                    t_sec=round(ts, 3),
                                    entity=ent,
                                    message=f"Spieler statisch ({p_disp:.1f}px) waehrend Ball {b_drift:.1f}px abwandert ({act})",
                                ))

    # 4. Ball continuity & physics checks
    shot_launched = False
    for idx, bl in enumerate(ball_layers):
        b_ts = float(bl.get("t_start", 0.0))
        b_te = float(bl.get("t_end", b_ts))
        anim = bl.get("anim") or {}
        pos = anim.get("pos") or []
        rot = anim.get("rot") or []

        # Intra-segment pullback check (before shot launch, on ground)
        if not shot_launched and len(pos) >= 3:
            seg_dx = float(pos[-1]["x"]) - float(pos[0]["x"])
            seg_dy = float(pos[-1]["y"]) - float(pos[0]["y"])
            seg_len = math.hypot(seg_dx, seg_dy)
            if seg_len >= 25.0:
                ux, uy = seg_dx / seg_len, seg_dy / seg_len
                for j in range(len(pos) - 1):
                    step_dx = float(pos[j + 1]["x"]) - float(pos[j]["x"])
                    step_dy = float(pos[j + 1]["y"]) - float(pos[j]["y"])
                    proj = step_dx * ux + step_dy * uy
                    if proj < -2.0 and abs(float(pos[j + 1].get("ground_y", pos[j + 1]["y"])) - float(pos[j + 1]["y"])) < 10.0:
                        report.findings.append(Finding(
                            severity="WARN",
                            code="BALL_PULLBACK",
                            t_sec=round(float(pos[j + 1].get("t", b_ts)), 3),
                            entity="ball",
                            message=f"Ball-Rueckbewegung ({proj:.1f}px entgegen Laufrichtung) in {bl.get('name', 'ball')}",
                        ))
                        break

        if idx + 1 >= len(ball_layers):
            continue
        nxt = ball_layers[idx + 1]
        n_ts = float(nxt.get("t_start", 0.0))
        n_anim = nxt.get("anim") or {}
        n_pos = n_anim.get("pos") or []
        n_rot = n_anim.get("rot") or []

        if abs(n_ts - b_te) > 0.05 or not pos or not n_pos:
            continue

        p_end = _sample_pos(pos, b_te)
        p_nxt = _sample_pos(n_pos, n_ts)
        if p_end and p_nxt:
            gap = math.hypot(p_nxt[0] - p_end[0], p_nxt[1] - p_end[1])
            if gap > 2.5:
                report.findings.append(Finding(
                    severity="ERROR",
                    code="BALL_POS_GAP",
                    t_sec=round(n_ts, 3),
                    entity="ball",
                    message=f"Ball-Positionssprung {gap:.2f}px ({bl.get('name')} -> {nxt.get('name')})",
                ))

        vx1, vy1, sp1 = _edge_velocity(pos, at_end=True)
        vx2, vy2, sp2 = _edge_velocity(n_pos, at_end=False)
        air_prev = bool(p_end and abs(p_end[2] - p_end[1]) > 8.0)
        p_nxt_2 = _sample_pos(n_pos, min(float(nxt.get("t_end", n_ts)), n_ts + 0.08))
        air_next = bool(p_nxt_2 and abs(p_nxt_2[2] - p_nxt_2[1]) > 8.0)
        is_shot_launch = (not shot_launched) and (sp2 > 260.0 or (air_next and not air_prev))
        if is_shot_launch:
            shot_launched = True

        # Ground-to-ground velocity/angle kink & pullback
        if not air_prev and not air_next and not is_shot_launch:
            kink_reasons: List[str] = []
            if sp1 < 10.0 and sp2 > 50.0:
                kink_reasons.append(f"Tempo {sp1:.1f}->{sp2:.1f}px/s")
            if sp1 >= 15.0 and sp2 >= 15.0:
                cos_a = max(-1.0, min(1.0, (vx1 * vx2 + vy1 * vy2) / (sp1 * sp2)))
                ang_deg = math.degrees(math.acos(cos_a))
                if ang_deg > 110.0 and not shot_launched:
                    report.findings.append(Finding(
                        severity="WARN",
                        code="BALL_PULLBACK",
                        t_sec=round(n_ts, 3),
                        entity="ball",
                        message=f"Richtungsumkehr ({ang_deg:.0f} Grad) an Ball-Naht {bl.get('name')} -> {nxt.get('name')}",
                    ))
                elif ang_deg > 35.0:
                    kink_reasons.append(f"Winkelknick {ang_deg:.1f} Grad")
            if kink_reasons:
                report.findings.append(Finding(
                    severity="WARN",
                    code="BALL_VEL_ANGLE_KINK",
                    t_sec=round(n_ts, 3),
                    entity="ball",
                    message=", ".join(kink_reasons) + f" ({bl.get('name')} -> {nxt.get('name')})",
                ))

        # Rotation continuity modulo 360° (skip intentional reset on shot launch)
        if rot and n_rot and not is_shot_launch:
            r_end = _sample_rot(rot, b_te)
            r_nxt = _sample_rot(n_rot, n_ts)
            if r_end is not None and r_nxt is not None:
                rdiff = _rot_mod360_diff(r_end, r_nxt)
                if rdiff > 10.0:
                    report.findings.append(Finding(
                        severity="WARN",
                        code="BALL_ROT_DISCONTINUITY",
                        t_sec=round(n_ts, 3),
                        entity="ball",
                        message=f"Rotationsbruch {r_end:.1f}->{r_nxt:.1f} Grad (mod 360: {rdiff:.1f} Grad)",
                    ))

    # 5. BALL_GK_Z_CONFLICT check (ball z_index > gk z_index while overlapping GK near/after goal)
    gk_layers = players_by_ent.get("player_gk") or []
    ge = comp_job.get("goal_event") or (timeline.get("goal_event") if isinstance(timeline, dict) else None) or {}
    t_goal_ref = float(ge.get("t_goal") or 0.0)
    for bl in ball_layers:
        b_ts, b_te = float(bl.get("t_start", 0.0)), float(bl.get("t_end", 0.0))
        b_z = _layer_z(bl)
        b_pos = (bl.get("anim") or {}).get("pos") or []
        if not b_pos:
            continue
        for gl in gk_layers:
            g_ts, g_te = float(gl.get("t_start", 0.0)), float(gl.get("t_end", 0.0))
            ov_start, ov_end = max(b_ts, g_ts), min(b_te, g_te)
            if ov_end <= ov_start + 1e-4:
                continue
            g_z = _layer_z(gl)
            if b_z <= g_z:
                continue
            if t_goal_ref > 0.0 and ov_end < t_goal_ref - 0.05:
                continue
            t_mid = 0.5 * (max(ov_start, t_goal_ref) + ov_end) if t_goal_ref > 0.0 else 0.5 * (ov_start + ov_end)
            bp = _sample_pos(b_pos, t_mid)
            g_pos = (gl.get("anim") or {}).get("pos") or []
            gp = _sample_pos(g_pos, t_mid) if g_pos else None
            if gp is None:
                pl = gl.get("placement") or {}
                if pl.get("initial_pos_x") is not None and pl.get("initial_pos_y") is not None:
                    gp = (float(pl["initial_pos_x"]), float(pl["initial_pos_y"]), float(pl["initial_pos_y"]))
            if bp and gp and abs(bp[0] - gp[0]) < 65.0 and abs(bp[1] - gp[1]) < 65.0:
                if t_goal_ref > 0.0 or bp[2] <= gp[2] + 5.0:
                    report.findings.append(Finding(
                        severity="WARN",
                        code="BALL_GK_Z_CONFLICT",
                        t_sec=round(t_mid, 3),
                        entity="ball",
                        message=f"Ball (z={b_z:.1f}) vor GK (z={g_z:.1f}) bei Overlap dx={bp[0]-gp[0]:+.1f}, dy={bp[1]-gp[1]:+.1f}",
                    ))
                    break

    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Read-only Pre-Flight Audit fuer OverTurbo Composite-Jobs.")
    parser.add_argument("job_json", help="Pfad zur Composite-Job-JSON (*.job.json / *.comp.json)")
    parser.add_argument("--timeline", default=None, help="Optionale Timeline-JSON")
    parser.add_argument("--playbook", default=None, help="Optionale Playbook-JSON")
    parser.add_argument("--project-root", default=None, help="Projekt-Wurzelverzeichnis")
    parser.add_argument("--expect-catalog-sha", default=None, help="Erwarteter 12-Char CATALOG_SHA")
    parser.add_argument("--no-assets", action="store_true", help="Disk-Asset-Pruefung ueberspringen")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Ausgabe als JSON")
    parser.add_argument("--strict", action="store_true", help="Auch WARN fuehrt zu Exit-Code 1")
    args = parser.parse_args(argv)

    comp_job = json.loads(Path(args.job_json).read_text(encoding="utf-8-sig"))
    tl = json.loads(Path(args.timeline).read_text(encoding="utf-8-sig")) if args.timeline else None
    pb = json.loads(Path(args.playbook).read_text(encoding="utf-8-sig")) if args.playbook else None

    rep = audit_scene_artifacts(
        comp_job=comp_job,
        timeline=tl,
        playbook=pb,
        project_root=args.project_root,
        check_assets=not args.no_assets,
        expect_catalog_sha=args.expect_catalog_sha,
    )
    if args.as_json:
        print(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(rep.format_brief())

    if rep.error_count > 0:
        return 1
    if args.strict and rep.warn_count > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
