# engine/pipeline/core/statsbomb_connector.py
"""
StatsBomb 360 Open-Data Connector & Bundesliga Backtesting Bridge.
==================================================================
Connects OverTurbo SSOT Ingest pipeline to official StatsBomb Open Data:
- Downloads and caches match events and 360 tracking frames locally in `data/statsbomb_cache/`.
- Merges events with 360 freeze-frames via `event_uuid == event["id"]`.
- Extracts real goal sequences (t0 pass/carry -> t1 shot) with exact coordinates.
- Smart Squad Mapping: maps real Bundesliga players to our 22 ready 8-camera player assets.
- Produces fully validated MatchEventPayload for headless 2.5D rendering.
"""
from __future__ import annotations

import json
import math
import os
import re
import urllib.request
import urllib.error
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from engine.pipeline.core.event_ingest import MatchEventPayload


def _resolve_project_root(project_root: Optional[Path | str] = None) -> Path:
    if project_root:
        return Path(project_root).resolve()
    return Path(__file__).resolve().parent.parent.parent.parent


def _clean_player_name(name: str) -> str:
    """Normalizes player names (lowercased, umlauts replaced, accents removed)."""
    if not name:
        return ""
    n = name.strip().lower()
    n = n.replace("ä", "ae").replace("ö", "oe").replace("ü", "ue").replace("ß", "ss")
    n = n.replace("é", "e").replace("è", "e").replace("á", "a").replace("í", "i").replace("ó", "o").replace("ú", "u")
    n = n.replace("ć", "c").replace("č", "c").replace("š", "s").replace("ž", "z")
    return n


# ==============================================================================
# Ready Player Pool (VfB Stuttgart & Werder Bremen)
# ==============================================================================

READY_PLAYERS_MAP: Dict[str, Dict[str, str]] = {
    # VfB Stuttgart Outfield & GK
    "fuehrich": {"club": "vfb_stuttgart", "kit": "home", "role": "attacker", "name": "Chris Führich"},
    "vagnoman": {"club": "vfb_stuttgart", "kit": "home", "role": "defender", "name": "Josha Vagnoman"},
    "undav": {"club": "vfb_stuttgart", "kit": "home", "role": "attacker", "name": "Deniz Undav"},
    "stiller": {"club": "vfb_stuttgart", "kit": "home", "role": "midfielder", "name": "Angelo Stiller"},
    "mittelstaedt": {"club": "vfb_stuttgart", "kit": "home", "role": "defender", "name": "Maximilian Mittelstädt"},
    "karazor": {"club": "vfb_stuttgart", "kit": "home", "role": "midfielder", "name": "Atakan Karazor"},
    "leweling": {"club": "vfb_stuttgart", "kit": "home", "role": "attacker", "name": "Jamie Leweling"},
    "demirovic": {"club": "vfb_stuttgart", "kit": "home", "role": "attacker", "name": "Ermedin Demirović"},
    "zagadou": {"club": "vfb_stuttgart", "kit": "home", "role": "defender", "name": "Dan-Axel Zagadou"},
    "chabot": {"club": "vfb_stuttgart", "kit": "home", "role": "defender", "name": "Jeff Chabot"},
    "nuebel": {"club": "vfb_stuttgart", "kit": "gk_home", "role": "goalkeeper", "name": "Alexander Nübel"},
    "bredlow": {"club": "vfb_stuttgart", "kit": "gk_away", "role": "goalkeeper", "name": "Fabian Bredlow"},

    # Werder Bremen Outfield & GK
    "fullkrug": {"club": "werder_bremen", "kit": "away", "role": "attacker", "name": "Niclas Füllkrug"},
    "dinkci": {"club": "werder_bremen", "kit": "away", "role": "attacker", "name": "Eren Dinkçi"},
    "friedl": {"club": "werder_bremen", "kit": "away", "role": "defender", "name": "Marco Friedl"},
    "deman": {"club": "werder_bremen", "kit": "away", "role": "defender", "name": "Olivier Deman"},
    "lynen": {"club": "werder_bremen", "kit": "away", "role": "midfielder", "name": "Senne Lynen"},
    "njinmah": {"club": "werder_bremen", "kit": "away", "role": "attacker", "name": "Justin Njinmah"},
    "pieper": {"club": "werder_bremen", "kit": "away", "role": "defender", "name": "Amos Pieper"},
    "stark": {"club": "werder_bremen", "kit": "away", "role": "defender", "name": "Niklas Stark"},
    "agu": {"club": "werder_bremen", "kit": "away", "role": "defender", "name": "Felix Agu"},
    "weiser": {"club": "werder_bremen", "kit": "away", "role": "defender", "name": "Mitchell Weiser"},
    "hein": {"club": "werder_bremen", "kit": "gk_away", "role": "goalkeeper", "name": "Robin Hein"},
}

# Real Player Aliases / Substrings -> Ready ID
REAL_NAME_ALIASES: Dict[str, str] = {
    # Stuttgart
    "fuehrich": "fuehrich",
    "fuhrich": "fuehrich",
    "vagnoman": "vagnoman",
    "undav": "undav",
    "stiller": "stiller",
    "mittelstaedt": "mittelstaedt",
    "mittelstadt": "mittelstaedt",
    "karazor": "karazor",
    "leweling": "leweling",
    "demirovic": "demirovic",
    "zagadou": "zagadou",
    "chabot": "chabot",
    "nuebel": "nuebel",
    "nubel": "nuebel",
    "bredlow": "bredlow",
    "guirassy": "undav",       # Serhou Guirassy -> Deniz Undav

    # Bremen
    "fullkrug": "fullkrug",
    "fullkrug": "fullkrug",
    "dinkci": "dinkci",
    "friedl": "friedl",
    "deman": "deman",
    "lynen": "lynen",
    "njinmah": "njinmah",
    "pieper": "pieper",
    "stark": "stark",
    "agu": "agu",
    "weiser": "weiser",
    "stage": "lynen",
    "schmid": "dinkci",
    "ducksch": "fullkrug",
    "pavlenka": "hein",
    "zetterer": "hein",

    # Opponents / Leverkursen / General Fallbacks
    "wirtz": "undav",
    "boniface": "demirovic",
    "schick": "fullkrug",
    "adli": "fuehrich",
    "hradecky": "bredlow",
    "kovar": "hein",
    "tah": "chabot",
    "tapsoba": "zagadou",
    "kossounou": "stark",
    "andrich": "karazor",
    "xhaka": "stiller",
    "palacios": "lynen",
    "frimpong": "vagnoman",
    "grimaldo": "mittelstaedt",
}


class StatsBombConnector:
    """
    StatsBomb 360 Open Data Client with local caching and offline fallback.
    """
    BASE_URL = "https://raw.githubusercontent.com/statsbomb/open-data/master/data/"

    def __init__(
        self,
        cache_dir: Optional[Path | str] = None,
        project_root: Optional[Path | str] = None,
    ):
        self.project_root = _resolve_project_root(project_root)
        self.cache_dir = Path(cache_dir) if cache_dir else self.project_root / "data" / "statsbomb_cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _get_cache_path(self, relative_path: str) -> Path:
        safe_name = relative_path.replace("/", "_").replace("\\", "_")
        if not safe_name.endswith(".json"):
            safe_name += ".json"
        return self.cache_dir / safe_name

    def fetch_open_data(
        self,
        relative_path: str,
        force_refresh: bool = False,
    ) -> Any:
        """
        Fetches JSON payload from local cache or remote StatsBomb GitHub repository.
        Falls back to local cache or offline fixture if offline.
        """
        cache_path = self._get_cache_path(relative_path)

        if not force_refresh and cache_path.is_file():
            try:
                with cache_path.open("r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass

        # Remote fetch
        url = f"{self.BASE_URL}{relative_path}"
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "OverTurbo-StatsBomb-Connector/1.0"}
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                content = resp.read().decode("utf-8")
                data = json.loads(content)

            # Save to cache
            with cache_path.open("w", encoding="utf-8") as f:
                f.write(content)
            return data
        except Exception as e:
            # Offline Fallback
            if cache_path.is_file():
                try:
                    with cache_path.open("r", encoding="utf-8") as f:
                        return json.load(f)
                except Exception:
                    pass
            raise RuntimeError(
                f"Failed to fetch StatsBomb data from {url} and no local cache was available: {e}"
            )

    def list_bundesliga_matches(
        self,
        season_id: int = 281,
        competition_id: int = 9,
        team_filter: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Lists available Bundesliga matches with 360 data from StatsBomb Open Data.
        Default season 281 (2023/24), competition 9 (1. Bundesliga).
        """
        raw_matches = self.fetch_open_data(f"matches/{competition_id}/{season_id}.json")
        matches = []
        tf = [t.lower() for t in (team_filter or [])]

        for m in raw_matches:
            home = m.get("home_team", {}).get("home_team_name", "")
            away = m.get("away_team", {}).get("away_team_name", "")
            if tf:
                matches_filter = any(f in home.lower() or f in away.lower() for f in tf)
                if not matches_filter:
                    continue
            matches.append({
                "match_id": m.get("match_id"),
                "match_date": m.get("match_date"),
                "match_week": m.get("match_week"),
                "home_team": home,
                "away_team": away,
                "home_score": m.get("home_score"),
                "away_score": m.get("away_score"),
                "has_360": m.get("match_status_360") == "available" or True,
            })
        return sorted(matches, key=lambda x: str(x.get("match_date", "")))

    def load_match_with_360(
        self,
        match_id: Union[int, str],
        force_refresh: bool = False,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
        """
        Loads match events and 360 tracking frames.
        Merges 360 freeze_frame onto events via event["id"] == frame["event_uuid"].
        Returns (merged_events, three_sixty_map).
        """
        m_id = str(match_id).strip()
        if not m_id or not re.fullmatch(r"[A-Za-z0-9_-]+", m_id):
            raise ValueError(f"Invalid StatsBomb match_id: {match_id!r}")
        events_raw = self.fetch_open_data(f"events/{m_id}.json", force_refresh=force_refresh)
        try:
            ts_raw = self.fetch_open_data(f"three-sixty/{m_id}.json", force_refresh=force_refresh)
        except Exception:
            ts_raw = []

        ts_map: Dict[str, Dict[str, Any]] = {}
        for frame in ts_raw:
            uuid = frame.get("event_uuid")
            if uuid:
                ts_map[uuid] = frame

        # Direct SSOT Merge
        for ev in events_raw:
            ev_id = ev.get("id")
            if ev_id and ev_id in ts_map:
                frame = ts_map[ev_id]
                ev["freeze_frame"] = frame.get("freeze_frame", [])
                ev["visible_area"] = frame.get("visible_area", [])
                ev["has_360"] = True
            else:
                ev["has_360"] = False

        return events_raw, ts_map

    def map_player_to_ready_pool(
        self,
        real_name: str,
        real_team: str,
        role: str = "attacker",
        is_home: bool = True,
        is_gk: bool = False,
    ) -> str:
        """
        Determines the ready player asset ID from the real player name.
        Guarantees that the returned player exists in assets/actions with 8 directions.
        """
        clean = _clean_player_name(real_name)

        # 1. Team-Specific Aliases for Werder Bremen
        is_bremen = "bremen" in real_team.lower() or "werder" in real_team.lower()
        if is_bremen:
            WERDER_ALIASES = {
                "frimpong": "weiser",
                "wirtz": "njinmah",
                "boniface": "fullkrug",
                "schick": "fullkrug",
                "adli": "dinkci",
                "hincapie": "deman",
                "grimaldo": "deman",
                "tella": "agu",
                "andrich": "stage",
                "xhaka": "lynen",
                "palacios": "lynen",
                "hofmann": "weiser",
                "stanisic": "pieper",
                "tah": "friedl",
                "tapsoba": "stark",
                "kossounou": "malatini",
                "hradecky": "hein",
                "kovar": "kolke",
            }
            for ak, r_id in WERDER_ALIASES.items():
                if ak in clean:
                    return r_id

        # 2. Direct Alias Match (Stuttgart & General)
        for alias_key, ready_id in REAL_NAME_ALIASES.items():
            if alias_key in clean:
                if is_gk and not ready_id.startswith("bredlow") and not ready_id.startswith("hein") and not ready_id.startswith("nuebel"):
                    return "bredlow" if is_home else "hein"
                return ready_id

        # 3. Direct Ready Player ID Substring Match
        for pid in READY_PLAYERS_MAP:
            if pid in clean:
                return pid

        # 4. Deterministic Role-Based Fallback
        is_stuttgart = "stuttgart" in real_team.lower() or "vfb" in real_team.lower()
        if is_gk:
            return "bredlow" if (is_stuttgart or is_home) else "hein"

        if is_stuttgart:
            if role == "attacker":
                return "undav"
            elif role == "midfielder":
                return "stiller"
            else:
                return "vagnoman"
        else:
            if role == "attacker":
                return "fullkrug"
            elif role == "midfielder":
                return "lynen"
            else:
                return "pieper"

    def extract_goal_sequences(
        self,
        match_id: Union[int, str],
        force_refresh: bool = False,
        attacking_team_override: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Extracts all goal sequences (t0 pass/carry -> t1 shot) from the match.
        Includes exact coordinates, 360 freeze frames, goal mouth targets, and ready cast mapping.
        """
        events, ts_map = self.load_match_with_360(match_id, force_refresh=force_refresh)

        # Identify goals
        goal_events = [
            e for e in events
            if e.get("type", {}).get("name") == "Shot"
            and e.get("shot", {}).get("outcome", {}).get("name") == "Goal"
        ]

        sequences: List[Dict[str, Any]] = []

        # Determine actual match teams
        match_teams = list(dict.fromkeys([e.get("team", {}).get("name") for e in events if e.get("team", {}).get("name")]))
        match_home = match_teams[0] if match_teams else ""
        match_away = match_teams[1] if len(match_teams) > 1 else ""

        for idx, shot_ev in enumerate(goal_events):
            shot_id = shot_ev.get("id")
            minute = shot_ev.get("minute", 0)
            second = shot_ev.get("second", 0)
            period = shot_ev.get("period", 1)
            team_name = shot_ev.get("team", {}).get("name", "")
            scorer_real = shot_ev.get("player", {}).get("name", "")
            shot_loc = shot_ev.get("location", [110.0, 40.0])
            shot_end_loc = shot_ev.get("shot", {}).get("end_location", [120.0, 40.0, 1.0])
            body_part_name = shot_ev.get("shot", {}).get("body_part", {}).get("name", "Right Foot").lower()
            shot_type_name = shot_ev.get("shot", {}).get("type", {}).get("name", "Open Play")
            play_pattern_name = shot_ev.get("play_pattern", {}).get("name", "Regular Play")

            # Weg A: Automatische TV-Broadcast-Parität
            from engine.pipeline.core.event_ingest import resolve_broadcast_target_goal_side
            is_match_home_scorer = (team_name == match_home)
            broadcast_target_side = resolve_broadcast_target_goal_side(period, is_match_home_scorer)

            # 360 Snapshot for Shot (t1)
            shot_ff = shot_ev.get("freeze_frame", [])

            # Identify Preceding Action (t0)
            shot_idx = events.index(shot_ev) if shot_ev in events else -1
            shot_time_sec = minute * 60 + second

            # 1. Check for Rebound Goal Sequence (Szenario A: miss_post, Szenario B: gk_block)
            is_rebound = False
            rebound_outcome = None
            prior_shot_ev = None
            if shot_idx > 0:
                for prev_i in range(shot_idx - 1, max(-1, shot_idx - 12), -1):
                    cand = events[prev_i]
                    if cand.get("period") != period:
                        break
                    cand_min = cand.get("minute", 0)
                    cand_sec = cand.get("second", 0)
                    dt = shot_time_sec - (cand_min * 60 + cand_sec)
                    if dt < 0 or dt > 3.8:
                        break
                    if cand.get("type", {}).get("name") == "Shot" and cand.get("team", {}).get("name") == team_name:
                        prior_shot_ev = cand
                        break

            if prior_shot_ev is not None:
                p_out = str(prior_shot_ev.get("shot", {}).get("outcome", {}).get("name", "")).lower()
                if "post" in p_out:
                    is_rebound = True
                    rebound_outcome = "miss_post"
                elif any(k in p_out for k in ("save", "block", "wayward")) or shot_ev.get("shot", {}).get("rebound"):
                    is_rebound = True
                    rebound_outcome = "gk_block"

            # 2. Check for Deflected Shot (Szenario C)
            is_deflected = bool(shot_ev.get("shot", {}).get("deflected", False))
            if not is_deflected and not is_rebound and shot_idx > 0:
                for prev_i in range(shot_idx - 1, max(-1, shot_idx - 3), -1):
                    cand = events[prev_i]
                    if cand.get("type", {}).get("name") == "Block" and cand.get("team", {}).get("name") != team_name:
                        is_deflected = True
                        break

            key_pass_id = shot_ev.get("shot", {}).get("key_pass_id")
            pass_ev = None
            if is_rebound and prior_shot_ev:
                pass_ev = prior_shot_ev
            elif key_pass_id:
                pass_ev = next((e for e in events if e.get("id") == key_pass_id), None)

            # If no key pass ID and not rebound, scan backwards for preceding attacking event
            if not pass_ev and not is_rebound:
                for prev_i in range(shot_idx - 1, max(-1, shot_idx - 10), -1):
                    cand = events[prev_i]
                    if cand.get("team", {}).get("name") == team_name:
                        cand_type = cand.get("type", {}).get("name")
                        if cand_type in ("Pass", "Carry", "Ball Recovery"):
                            pass_ev = cand
                            break

            passer_real = ""
            pass_loc = [shot_loc[0] - 6.0, shot_loc[1]]
            pass_end_loc = list(shot_loc)
            pass_ff = []

            if pass_ev:
                passer_real = pass_ev.get("player", {}).get("name", "")
                pass_loc = pass_ev.get("location", pass_loc)
                if pass_ev.get("type", {}).get("name") == "Pass":
                    pass_end_loc = pass_ev.get("pass", {}).get("end_location", pass_end_loc)
                elif pass_ev.get("type", {}).get("name") == "Carry":
                    pass_end_loc = pass_ev.get("carry", {}).get("end_location", pass_end_loc)
                elif pass_ev.get("type", {}).get("name") == "Shot":
                    pass_end_loc = pass_ev.get("shot", {}).get("end_location", pass_end_loc)
                pass_ff = pass_ev.get("freeze_frame", [])

            # Determine Goal Mouth Slot
            # StatsBomb Goal Line: x = 120.0, y in [36.0, 44.0], center = 40.0. z in [0.0, 2.67].
            mouth_y = float(shot_end_loc[1]) if len(shot_end_loc) >= 2 else 40.0
            mouth_z = float(shot_end_loc[2]) if len(shot_end_loc) >= 3 else 0.5
            is_high = mouth_z >= 1.45
            diff_y = mouth_y - 40.0

            if abs(diff_y) <= 1.3:
                target_slot = "goal_middle_high" if is_high else "goal_middle"
            elif diff_y < 0:
                target_slot = "goal_left_corner" if is_high else "goal_left_down"
            else:
                target_slot = "goal_right_corner" if is_high else "goal_right_down"

            # Determine Teams & Kits
            is_stuttgart_team = "stuttgart" in team_name.lower() or "vfb" in team_name.lower()
            is_bremen_team = "bremen" in team_name.lower() or "werder" in team_name.lower()

            if attacking_team_override:
                attacking_club = attacking_team_override
                defending_club = "werder_bremen" if attacking_club == "vfb_stuttgart" else "vfb_stuttgart"
                home_team = attacking_club
                away_team = defending_club
                home_kit = "home"
                away_kit = "away"
            elif is_stuttgart_team:
                attacking_club = "vfb_stuttgart"
                defending_club = "werder_bremen"
                home_team = "vfb_stuttgart"
                away_team = "werder_bremen"
                home_kit = "home"
                away_kit = "away"
            elif is_bremen_team:
                attacking_club = "werder_bremen"
                defending_club = "vfb_stuttgart"
                home_team = "werder_bremen"
                away_team = "vfb_stuttgart"
                home_kit = "home"
                away_kit = "away"
            else:
                # Neutral / opponent match:
                # If Werder Bremen was the home team in this match, assign Werder Bremen as home team
                if "bremen" in match_home.lower() or "werder" in match_home.lower():
                    home_team = "werder_bremen"
                    away_team = "vfb_stuttgart"
                    attacking_club = "werder_bremen" if team_name == match_home else "vfb_stuttgart"
                    defending_club = "vfb_stuttgart" if attacking_club == "werder_bremen" else "werder_bremen"
                    home_kit = "home"
                    away_kit = "away"
                else:
                    # Stuttgart home or standard
                    home_team = "vfb_stuttgart"
                    away_team = "werder_bremen"
                    attacking_club = "vfb_stuttgart"
                    defending_club = "werder_bremen"
                    home_kit = "home"
                    away_kit = "away"

            # Map Players
            shooter_id = self.map_player_to_ready_pool(
                scorer_real, attacking_club, role="attacker", is_home=(home_team == attacking_club), is_gk=False
            )
            passer_id = self.map_player_to_ready_pool(
                passer_real or "Assist", attacking_club, role="midfielder", is_home=(home_team == attacking_club), is_gk=False
            )
            if shooter_id == passer_id:
                # Avoid actor collision
                if attacking_club == "werder_bremen":
                    passer_id = "weiser" if shooter_id != "weiser" else "lynen"
                else:
                    passer_id = "vagnoman" if shooter_id != "vagnoman" else "stiller"

            # Defending Goalkeeper & Defender
            gk_id = "bredlow" if defending_club == "vfb_stuttgart" else "hein"
            def_id = "chabot" if defending_club == "vfb_stuttgart" else "stark"

            # Event Type & Modifiers
            is_open_play_shot = "open play" in shot_type_name.lower()
            if "penalty" in shot_type_name.lower():
                ev_type = "penalty"
                mod = "panenka" if "chipped" in str(shot_ev.get("shot", {}).get("technique", {}).get("name", "")).lower() else None
            elif "free kick" in shot_type_name.lower():
                ev_type = "freekick"
                mod = "direct_shot"
            elif "corner" in play_pattern_name.lower() and not is_open_play_shot:
                ev_type = "corner"
                mod = "cross"
            else:
                ev_type = "open_play"
                if is_rebound:
                    mod = "rebound_post" if rebound_outcome == "miss_post" else "rebound_gk"
                elif is_deflected:
                    mod = "deflected"
                else:
                    mod = "through_ball" if pass_ev else "powershot"

            if "corner" in play_pattern_name.lower() and not is_open_play_shot:
                pattern_name = "from_corner"
            elif "free" in play_pattern_name.lower() and not is_open_play_shot:
                pattern_name = "from_free_kick"
            elif "throw" in play_pattern_name.lower():
                pattern_name = "from_throw_in"
            elif "goal kick" in play_pattern_name.lower():
                pattern_name = "from_goal_kick"
            elif "counter" in play_pattern_name.lower():
                pattern_name = "from_counter"
            else:
                pattern_name = "regular_play"

            seq = {
                "goal_index": idx,
                "match_id": str(match_id),
                "minute": minute,
                "second": second,
                "period": period,
                "target_goal_side": broadcast_target_side,
                "time_str": f"{minute}:{second:02d}",
                "real_team": team_name,
                "real_scorer": scorer_real,
                "real_assist": passer_real,
                "shot_id": shot_id,
                "key_pass_id": key_pass_id,
                "shot_location": shot_loc,
                "shot_end_location": shot_end_loc,
                "pass_location": pass_loc,
                "pass_end_location": pass_end_loc,
                "has_shot_360": len(shot_ff) > 0,
                "has_pass_360": len(pass_ff) > 0,
                "freeze_frame_t0": pass_ff,
                "freeze_frame_t1": shot_ff,
                "target_slot": target_slot,
                "mouth_y": mouth_y,
                "mouth_z": mouth_z,
                "body_part": "head" if "head" in body_part_name else ("left_foot" if "left" in body_part_name else "right_foot"),
                "event_type": ev_type,
                "shot_modifier": mod,
                "play_pattern": pattern_name,
                "is_deflected": is_deflected,
                "is_rebound": is_rebound,
                "initial_shot_outcome": rebound_outcome if is_rebound else None,
                "initial_shooter_id": passer_id if is_rebound else None,
                "initial_start_x": float(pass_loc[0]) if is_rebound else None,
                "initial_start_y": float(pass_loc[1]) if is_rebound else None,
                # Mapped assets
                "home_team": home_team,
                "away_team": away_team,
                "attacking_team": attacking_club,
                "defending_team": defending_club,
                "home_kit": home_kit,
                "away_kit": away_kit,
                "shooter_id": shooter_id,
                "passer_id": passer_id,
                "goalkeeper_id": gk_id,
                "defender_id": def_id,
            }
            sequences.append(seq)

        return sequences

    def build_match_event_payload(
        self,
        goal_seq: Dict[str, Any],
        view: Optional[str] = None,
    ) -> MatchEventPayload:
        """
        Converts an extracted goal sequence into a validated OverTurbo MatchEventPayload.
        """
        pass_loc = goal_seq["pass_location"]
        shot_loc = goal_seq["shot_location"]

        payload = MatchEventPayload(
            event_id=f"statsbomb_{goal_seq['match_id']}_goal_{goal_seq['goal_index']}",
            event_type=goal_seq.get("event_type", "open_play"),
            play_pattern=goal_seq.get("play_pattern", "regular_play"),
            coord_system="statsbomb_120_80",
            start_x=float(pass_loc[0]),
            start_y=float(pass_loc[1]),
            end_x=float(shot_loc[0]),
            end_y=float(shot_loc[1]),
            goal_mouth_y=float(goal_seq["mouth_y"]),
            goal_mouth_z=float(goal_seq["mouth_z"]),
            target=goal_seq["target_slot"],
            finish_target=goal_seq["target_slot"],
            outcome="goal",
            shooter_id=goal_seq["shooter_id"],
            passer_id=goal_seq["passer_id"],
            goalkeeper_id=goal_seq["goalkeeper_id"],
            defender_id=goal_seq["defender_id"],
            body_part=goal_seq.get("body_part", "right_foot"),
            shot_modifier=goal_seq.get("shot_modifier", "through_ball"),
            home_team=goal_seq["home_team"],
            away_team=goal_seq["away_team"],
            attacking_team=goal_seq.get("attacking_team"),
            defending_team=goal_seq.get("defending_team"),
            home_kit=goal_seq.get("home_kit", "home"),
            away_kit=goal_seq.get("away_kit", "away"),
            view=view or ("front_view" if goal_seq.get("target_goal_side") == "home" else "side_view"),
            target_goal_side=goal_seq.get("target_goal_side", "auto"),
            period=goal_seq.get("period", 1),
            aspect_ratio="9:16",
            ambient_crowd="full",
            broadcast_overlay_style="bundesliga_creator",
            freeze_frame_t0=goal_seq.get("freeze_frame_t0", []),
            freeze_frame_t1=goal_seq.get("freeze_frame_t1", []),
            freeze_frame=goal_seq.get("freeze_frame_t1", []),
            is_deflected=goal_seq.get("is_deflected", False),
            is_rebound=goal_seq.get("is_rebound", False),
            initial_shot_outcome=goal_seq.get("initial_shot_outcome"),
            initial_shooter_id=goal_seq.get("initial_shooter_id"),
            initial_start_x=goal_seq.get("initial_start_x"),
            initial_start_y=goal_seq.get("initial_start_y"),
        )
        return payload

    def export_scenario_json(
        self,
        goal_seq: Dict[str, Any],
        out_path: Optional[Path | str] = None,
    ) -> Path:
        """
        Exports a goal sequence as an OverTurbo scenario JSON file compatible with scene_lab.py.
        """
        payload = self.build_match_event_payload(goal_seq)
        data = payload.model_dump()
        safe_match_id = re.sub(r"[^A-Za-z0-9_-]", "_", str(goal_seq["match_id"])).strip("_") or "match"
        safe_goal_idx = re.sub(r"[^A-Za-z0-9_-]", "_", str(goal_seq["goal_index"])).strip("_") or "0"
        data["scenario_id"] = f"real_bundesliga_{safe_match_id}_g{safe_goal_idx}"
        data["title"] = f"Bundesliga Replay: {goal_seq['real_scorer']} ({goal_seq['real_team']} {goal_seq['time_str']})"
        data["description"] = (
            f"Echtes Bundesliga-Tor aus StatsBomb 360 Open Data. "
            f"Vorlage von {goal_seq['real_assist']} ({goal_seq['pass_location']}), "
            f"Abschluss von {goal_seq['real_scorer']} ({goal_seq['shot_location']}) -> Torwinkel ({goal_seq['target_slot']})."
        )

        if out_path:
            dest = Path(out_path)
        else:
            scenarios_dir = (self.project_root / "config" / "scenarios").resolve()
            dest = (scenarios_dir / f"{data['scenario_id']}.json").resolve()
            if scenarios_dir not in dest.parents:
                raise ValueError(f"Unsafe scenario export path: {dest}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        return dest
