# engine/pipeline/core/commentary_director.py
"""
Phase 2: Zentraler Kommentator-Director + austauschbares TTS + SHA256-Cache.
- 2-Beat-Skript-Generator (`setup_beat` + `goal_beat`) mit Aussprache-Lexikon.
- Audio-Tag-Weiche (`[...]` nur bei `elevenlabs` + `eleven_v3*`/`eleven_v4*`).
- ElevenLabs REST-API via `urllib.request` (kein SDK-Zwang) + automatischer Modell-Fallback.
- 2-Beat-Timing-Sync (`atempo <= 1.15x` / Overlap-Schutz) -> `commentary_wav` für `AudioDirector`.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from pipeline.core.audio_sfx import _resolve_project_root

DEFAULT_VOICE_ID = "h3nWLtnyp5JkWNEyr02G"
DEFAULT_MODEL_ID = "eleven_v4_turbo"

_GERMAN_UNITS = (
    "null", "eins", "zwei", "drei", "vier", "fünf", "sechs", "sieben", "acht", "neun",
    "zehn", "elf", "zwölf", "dreizehn", "vierzehn", "fünfzehn", "sechzehn", "siebzehn", "achtzehn", "neunzehn",
)
_GERMAN_TENS = ("", "", "zwanzig", "dreißig", "vierzig", "fünfzig", "sechzig", "siebzig", "achtzig", "neunzig")


def number_to_german_words(n: int) -> str:
    n = int(round(n))
    if n < 0:
        return "null"
    if n < 20:
        return _GERMAN_UNITS[n]
    if n < 100:
        t, u = divmod(n, 10)
        if u == 0:
            return _GERMAN_TENS[t]
        u_word = "ein" if u == 1 else _GERMAN_UNITS[u]
        return f"{u_word}und{_GERMAN_TENS[t]}"
    return str(n)


def load_pronunciation_dict(project_root: Optional[Path | str] = None) -> Dict[str, Dict[str, str]]:
    root = _resolve_project_root(project_root)
    p = root / "config" / "engine" / "pronunciation.json"
    if p.is_file():
        try:
            data = json.loads(p.read_text(encoding="utf-8-sig"))
            return {
                "clubs": dict(data.get("clubs") or {}),
                "players": dict(data.get("players") or {}),
            }
        except Exception:
            pass
    return {"clubs": {}, "players": {}}


def resolve_club_callout(club_id: str, pron: Dict[str, Dict[str, str]]) -> str:
    cid = str(club_id or "").strip().lower()
    if cid in pron.get("clubs", {}):
        return pron["clubs"][cid]
    cleaned = re.sub(r"^(fc_|sv_|sc_|rb_|vfb_|tsg_|1_fc_)", "", cid)
    return cleaned.replace("_", " ").strip().title() or "das Heimteam"


def resolve_player_pronunciation(
    player_id: str,
    display_name: Optional[str],
    pron: Dict[str, Dict[str, str]],
    project_root: Optional[Path | str] = None,
) -> Tuple[str, str]:
    """Gibt (FullName, LastName) mit angewandter Aussprache-Korrektur zurück."""
    pid = str(player_id or "").strip().lower()
    players_map = pron.get("players", {})
    raw_name = str(display_name or "").strip()
    if not raw_name and pid:
        root = _resolve_project_root(project_root)
        pcfg = root / "config" / "players" / f"{pid}.json"
        if pcfg.is_file():
            try:
                d = json.loads(pcfg.read_text(encoding="utf-8-sig"))
                raw_name = str(d.get("display_name") or d.get("name") or "").strip()
            except Exception:
                pass
    if not raw_name:
        raw_name = pid.replace("_", " ").title() or "Stürmer"

    parts = raw_name.split()
    last = parts[-1] if parts else raw_name
    if pid in players_map:
        corr = players_map[pid]
        if len(parts) > 1:
            parts[-1] = corr
            return " ".join(parts), corr
        return corr, corr
    return raw_name, last


def apply_audio_tag_policy(text: str, provider: str, model_id: str) -> str:
    """
    Behält `[...]`-Audio-Tags ausschließlich bei `elevenlabs` + `eleven_v3*`/`eleven_v4*`.
    Für alle anderen Modelle/Provider werden `[...]` sauber entfernt.
    """
    prov = str(provider or "").strip().lower()
    mod = str(model_id or "").strip().lower()
    if prov == "elevenlabs" and (mod.startswith("eleven_v3") or mod.startswith("eleven_v4")):
        return re.sub(r"\s+", " ", text).strip()
    stripped = re.sub(r"\[[^\]]*\]", "", text)
    return re.sub(r"\s+", " ", stripped).strip()


def build_commentary_script(
    tl_act12: Dict[str, Any],
    playbook: Optional[Dict[str, Any]] = None,
    project_root: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """
    Erzeugt deterministisch 2 kurze deutsche Kommentar-Beats (`setup_beat` + `goal_beat`)
    passend zu Tortyp, Distanz, Torschütze, Torwart und neuem Spielstand.
    """
    pron = load_pronunciation_dict(project_root)
    root = _resolve_project_root(project_root)
    render_raw = dict(tl_act12.get("render") or {})
    ge = tl_act12.get("goal_event") or render_raw.get("goal_event") or {}
    mc = render_raw.get("match_context") or (playbook or {}).get("match_context") or {}

    pb_type = str((playbook or {}).get("playbook_type") or (tl_act12.get("playbook") or {}).get("playbook_type") or render_raw.get("playbook_type") or "open_play").lower()
    render_for_ssot = dict(render_raw)
    if ge and not render_for_ssot.get("goal_event"):
        render_for_ssot["goal_event"] = ge
    if pb_type and not render_for_ssot.get("playbook_type"):
        render_for_ssot["playbook_type"] = pb_type

    from pipeline.resolvers.ui_resolver import calculate_goal_distance_and_finish_label

    ssot_dist_m, ssot_finish_lbl = calculate_goal_distance_and_finish_label(render_for_ssot, root)
    finish_label = str(ge.get("finish_label") or ssot_finish_lbl or "").lower()
    is_header = ("kopfball" in finish_label or "header" in finish_label)
    pb_outcome = str((playbook or {}).get("outcome") or render_raw.get("outcome") or ge.get("outcome") or "").strip().lower()
    if "is_goal" in ge:
        is_goal = bool(ge["is_goal"])
    elif pb_outcome in ("save", "saved", "miss", "post", "woodwork", "blocked"):
        is_goal = False
    else:
        is_goal = True
    is_rebound_goal = bool(
        is_goal
        and (
            ge.get("is_rebound")
            or ge.get("is_rebound_goal")
            or str(ssot_finish_lbl or finish_label).strip().upper() == "ABSTAUBER"
        )
    )
    t_goal_1 = float(ge.get("t_goal") or 2.4)
    dist_m = int(math.floor(float(ssot_dist_m) + 0.5))
    dist_words = number_to_german_words(max(1, dist_m))

    scorer_pid = str(ge.get("scoring_player") or "").strip().lower()
    if not scorer_pid:
        sid = str(ge.get("scorer_id") or "")
        scorer_pid = sid.replace("player_", "") if sid.startswith("player_") else sid
    if not scorer_pid:
        cast_map = (playbook or {}).get("cast") or render_raw.get("cast") or (tl_act12.get("playbook") or {}).get("cast") or {}
        scorer_pid = str(cast_map.get("striker") or cast_map.get("shooter") or cast_map.get("attacker") or "").strip().lower()
    gk_pid = ""
    for ent in tl_act12.get("entities", []):
        if ent.get("entity_id") == "player_gk" or ent.get("entity_type") == "goalkeeper":
            gk_pid = str(ent.get("player_id") or "")
            break
    if not gk_pid:
        home_c = str(mc.get("home_team") or "").strip().lower()
        away_c = str(mc.get("away_team") or "").strip().lower()
        atk_c = str(ge.get("scoring_team") or mc.get("attacking_team") or home_c).strip().lower()
        def_c = away_c if (atk_c == home_c and away_c) else home_c
        if def_c:
            cfile = root / "config" / "clubs" / f"{def_c}.json"
            if cfile.is_file():
                try:
                    cd = json.loads(cfile.read_text(encoding="utf-8-sig"))
                    gk_pid = str((cd.get("roster") or {}).get("gk") or (cd.get("squad") or {}).get("gk") or "").strip().lower()
                except Exception:
                    pass

    shooter_full, shooter_last = resolve_player_pronunciation(scorer_pid, None, pron, project_root)
    _, gk_last = resolve_player_pronunciation(gk_pid, None, pron, project_root)

    scoring_team = str(ge.get("scoring_team") or mc.get("attacking_team") or mc.get("home_team") or "").lower()
    home_team = str(mc.get("home_team") or "").lower()
    away_team = str(mc.get("away_team") or "").lower()
    is_own_goal = bool(ge.get("is_own_goal", False) or mc.get("is_own_goal", False) or (playbook or {}).get("is_own_goal", False))
    scoring_is_away = bool(scoring_team and away_team and scoring_team == away_team)

    benefiting_team = str(ge.get("benefiting_team") or scoring_team or home_team).lower()
    club_call = resolve_club_callout(benefiting_team or home_team, pron)
    if club_call.startswith("den "):
        club_nom = "der " + club_call[4:]
    else:
        club_nom = club_call
    club_nom_cap = club_nom[0].upper() + club_nom[1:] if club_nom else club_nom

    h_sc = int(mc.get("home_score", 0))
    a_sc = int(mc.get("away_score", 0))
    if is_goal:
        if scoring_is_away:
            a_sc += 1
        else:
            h_sc += 1
    score_txt = f"{number_to_german_words(h_sc).capitalize()} zu {number_to_german_words(a_sc)}"

    raw_min = mc.get("minute") or mc.get("time_str") or "0"
    m_min = re.search(r"(\d+)", str(raw_min))
    minute_val = int(m_min.group(1)) if m_min else 0
    is_late_goal = bool(is_goal and minute_val >= 85)

    is_equalizer = bool(is_goal and h_sc == a_sc)
    scoring_sc = a_sc if scoring_is_away else h_sc
    other_sc = h_sc if scoring_is_away else a_sc
    is_go_ahead = bool(is_goal and scoring_sc == other_sc + 1)
    is_comeback = bool(is_goal and scoring_sc < other_sc)
    player_goal_count = int(ge.get("player_goal_count") or 1)

    director_note = str(
        mc.get("commentary_note")
        or (playbook or {}).get("commentary_note")
        or ge.get("commentary_note")
        or ""
    ).strip()
    is_fact_note = bool(
        re.search(r"\b(?:saison|rekord|meilenstein|jubiläum|zum\s+ersten\s+mal)\b", director_note, re.IGNORECASE)
        or re.match(r"\s*\d+\.\s", director_note)
    )
    note_in_setup = bool(
        director_note
        and not is_fact_note
        and t_goal_1 >= 3.2
        and not is_rebound_goal
    )
    director_energy = str(
        mc.get("commentary_energy")
        or (playbook or {}).get("commentary_energy")
        or ge.get("commentary_energy")
        or "standard"
    ).strip().lower()
    if director_energy not in ("standard", "traumtor", "last_minute"):
        director_energy = "standard"
    persona = os.environ.get("OVERTURBO_COMMENTARY_PERSONA", "standard").strip().lower()
    if persona != "cult":
        persona = "standard"

    seed_raw = f"{mc.get('fixture_id', '')}|{mc.get('minute', '')}|{scorer_pid}|{pb_type}|{ge.get('target', '')}|{int(is_own_goal)}"
    if director_energy != "standard" or director_note:
        seed_raw += f"|{director_energy}|{director_note}"
    if persona == "cult":
        seed_raw += "|cult"
    variant = int(hashlib.sha256(seed_raw.encode("utf-8")).hexdigest()[:8], 16)

    setup_beat: Optional[str] = None
    if t_goal_1 >= 1.8:
        if is_rebound_goal:
            setup_beat = "[excited, fast] Stark gehalten! Nachschuss!"
        elif t_goal_1 < 3.2:
            if pb_type == "corner":
                setup_beat = "[tense, fast] Achtung, die Ecke!"
            elif pb_type == "penalty":
                setup_beat = f"[tense, fast] Ruhig bleiben, {shooter_last}!"
            elif pb_type == "freekick":
                setup_beat = f"[tense, fast] Anlauf, {shooter_last}, jetzt!"
            elif is_header:
                setup_beat = f"[tense, fast] Flanke auf {shooter_last}!"
            elif is_own_goal:
                setup_beat = "[tense, fast] Achtung, da kommt er!"
            else:
                setup_beat = f"[tense, fast] Achtung, {shooter_last}, jetzt!"
        elif persona == "cult":
            if note_in_setup:
                setup_beat = f"[tense, speeding up] Schau dir das an... {director_note.rstrip('.!')} — gleich wird's gefährlich..."
            elif is_own_goal:
                setup_beat = "[tense, speeding up] Huiuiui! Der Ball kommt gefährlich rein... wer ist da noch dran?"
            elif is_header:
                setup_beat = f"[tense, speeding up] Schau dir das an... Flanke auf {shooter_last} — der steigt hoch..."
            elif pb_type == "freekick":
                setup_beat = f"[tense, speeding up] Jetzt läuft {shooter_last} an... alle warten — der zieht ab..."
            elif pb_type == "penalty":
                setup_beat = f"[tense, speeding up] Ganz ruhig jetzt... {shooter_last} vom Punkt — Anlauf..."
            elif pb_type == "corner":
                setup_beat = f"[tense, speeding up] Huiuiui! Die Ecke kommt rein... {shooter_last} lauert schon..."
            else:
                setup_beat = f"[tense, speeding up] Schau dir das an... {shooter_last} hat Platz — er zieht ab..."
        elif note_in_setup:
            setup_beat = f"[like a sports commentator, speeding up] {director_note.rstrip('.!')}..."
        else:
            if is_own_goal:
                cands = [
                    "[like a sports commentator, speeding up] Gefährlicher Ball in den Strafraum...",
                    "[like a sports commentator, speeding up] Scharfe Hereingabe vor das Tor...",
                ]
            elif is_header:
                cands = [
                    f"[like a sports commentator, speeding up] Flanke rein auf {shooter_last}...",
                    f"[like a sports commentator, speeding up] Hoher Ball auf {shooter_last}...",
                ]
            elif pb_type == "freekick":
                cands = [
                    f"[like a sports commentator, speeding up] Jetzt läuft {shooter_last} an...",
                    f"[like a sports commentator, speeding up] Direkter Freistoß, {shooter_last}...",
                ]
            elif pb_type == "penalty":
                cands = [
                    f"[like a sports commentator, speeding up] Jetzt {shooter_last} vom Punkt...",
                    f"[like a sports commentator, speeding up] Elfmeter für {club_call}...",
                ]
            elif pb_type == "corner":
                cands = [
                    f"[like a sports commentator, speeding up] Ecke rein in den Strafraum...",
                    f"[like a sports commentator, speeding up] Hohe Ecke auf {shooter_last}...",
                ]
            else:
                cands = [
                    f"[like a sports commentator, speeding up] Steilpass auf {shooter_last}...",
                    f"[like a sports commentator, speeding up] Jetzt hat {shooter_last} Platz...",
                ]
            setup_beat = cands[variant % len(cands)]

    if is_header:
        action_desc = "Kopfball"
    elif pb_type == "freekick":
        action_desc = "Freistoß"
    elif pb_type == "penalty":
        action_desc = "Elfmeter"
    elif pb_type == "corner":
        action_desc = "Abschluss nach Ecke"
    else:
        action_desc = "Schuss"

    if persona == "cult":
        if not is_goal:
            goal_beat = f"[excited, shouts] Huiuiui! {gk_last} hält den Abschluss von {shooter_last}... was für eine Glanzleistung!"
        elif is_own_goal:
            goal_beat = f"[excited, shouts] Huiuiui! Eigentor von {shooter_last}... {score_txt} für {club_call} — ist denn das zu fassen?!"
        elif is_equalizer:
            goal_beat = f"[excited, shouts] JAAA! {shooter_full}! {score_txt} — was für ein Ding!"
        elif is_late_goal and is_go_ahead:
            goal_beat = f"[excited, shouts] Ist denn das zu fassen?! {shooter_full}! {score_txt} — die Führung in letzter Minute!"
        elif is_comeback:
            goal_beat = f"[excited, shouts] Da schlägt er ein! {shooter_last} bringt sie zurück... nur noch {score_txt}!"
        elif is_go_ahead:
            goal_beat = f"[excited, shouts] Huiuiui! {shooter_full}! {score_txt} — da ist die Führung!"
        elif pb_type == "penalty":
            goal_beat = f"[excited, shouts] JAAA! {shooter_last} bleibt eiskalt... {score_txt} — keine Chance vom Punkt!"
        else:
            goal_beat = f"[excited, shouts] JAAA! {shooter_full}! {score_txt} — was für ein Ding!"
    elif is_goal:
        if is_own_goal:
            if is_equalizer:
                og_cands = [
                    f"[excited, shouts] EIGENTOR! {shooter_last} lenkt den Ball ins eigene Netz! Ausgleich, {score_txt}!",
                    f"[excited, shouts] BITTER! Eigentor von {shooter_last}! {score_txt}, alles wieder offen!",
                ]
            else:
                og_cands = [
                    f"[excited, shouts] EIGENTOR! {shooter_last} lenkt den Ball ins eigene Netz! {score_txt} für {club_call}!",
                    f"[excited, shouts] UNGLÜCKLICH! Eigentor von {shooter_last}! {score_txt} für {club_call}!",
                ]
            goal_beat = og_cands[variant % len(og_cands)]
        elif pb_type == "penalty":
            if is_equalizer:
                pen_cands = [
                    f"[excited, shouts] TOOR! {shooter_last}! Ausgleich vom Punkt, {score_txt}! [like a sports commentator] Keine Chance für {gk_last}!",
                    f"[excited, shouts] AUSGLEICH! {shooter_last} bleibt eiskalt vom Punkt! {score_txt}!",
                    f"[excited, shouts] TOOR! {score_txt}! {club_nom_cap} gleicht aus — {shooter_last} verwandelt sicher!",
                ]
            else:
                pen_cands = [
                    f"[excited, shouts] TOOR! {shooter_last}! {score_txt} für {club_call}! [like a sports commentator] Eiskalt vom Punkt, keine Chance für {gk_last}!",
                    f"[excited, shouts] DRIN! {shooter_last} verwandelt sicher! {score_txt} für {club_call}!",
                    f"[excited, shouts] TOOR! {score_txt} für {club_call}! {shooter_last} lässt {gk_last} vom Punkt keine Chance!",
                ]
            goal_beat = pen_cands[variant % len(pen_cands)]
        else:
            # Normale Tore (Open Play, Kopfball, Freistoß, Ecke) mit Match-Kontext & 8+ Varianten
            if director_energy == "traumtor":
                traum_cands = [
                    f"[excited, shouts] WAS FÜR EIN TRAUMTOR! {shooter_full}! {score_txt} für {club_call}! [like a sports commentator] Unfassbarer {action_desc} aus {dist_words} Metern!",
                    f"[excited, shouts] TRAUMTOR! {shooter_last} hämmert ihn rein! {score_txt} für {club_call}! [like a sports commentator] {gk_last} kann nur hinterherschauen!",
                ]
                goal_beat = traum_cands[variant % len(traum_cands)]
            elif director_energy == "last_minute":
                lm_cands = [
                    f"[excited, shouts] WAHNSINN IN DER SCHLUSSPHASE! TOOR! {shooter_full}! {score_txt} für {club_call}!",
                    f"[excited, shouts] EKSTASE IN LETZTER MINUTE! {shooter_last} macht das {score_txt} für {club_call}!",
                ]
                goal_beat = lm_cands[variant % len(lm_cands)]
            elif is_equalizer:
                ctx_cands = [
                    f"[excited, shouts] AUSGLEICH! {shooter_full}! {score_txt}! [like a sports commentator] {action_desc} aus {dist_words} Metern, unhaltbar für {gk_last}!",
                    f"[excited, shouts] JAAA! {shooter_last}! {score_txt} — was für ein Ausgleich!",
                    f"[excited, shouts] DA IST DER AUSGLEICH! {shooter_last} macht das {score_txt}! [like a sports commentator] Was für ein {action_desc}!",
                ]
                if is_late_goal:
                    ctx_cands.append(
                        f"[excited, shouts] SPÄTER AUSGLEICH! {shooter_last} in der Schlussphase! {score_txt}!"
                    )
                goal_beat = ctx_cands[variant % len(ctx_cands)]
            elif is_late_goal and is_go_ahead:
                late_cands = [
                    f"[excited, shouts] WAHNSINN! SPÄTE FÜHRUNG! {shooter_last} macht das {score_txt} für {club_call}!",
                    f"[excited, shouts] IN LETZTER MINUTE! TOOR! {shooter_full}! {score_txt} für {club_call}!",
                ]
                goal_beat = late_cands[variant % len(late_cands)]
            elif is_comeback:
                cb_cands = [
                    f"[excited, shouts] ANSCHLUSSTREFFER! {shooter_last} verkürzt auf {score_txt}! [like a sports commentator] {action_desc} aus {dist_words} Metern!",
                    f"[excited, shouts] TOOR! {shooter_last} bringt {club_call} wieder ran! Nur noch {score_txt}!",
                ]
                goal_beat = cb_cands[variant % len(cb_cands)]
            else:
                brace_tag = "Doppelpack! " if player_goal_count == 2 else ("Hattrick! " if player_goal_count >= 3 else "")
                lead_tag = "Führung! " if is_go_ahead and h_sc + a_sc > 1 else ""
                gen_cands = [
                    f"[excited, shouts] TOOR! {brace_tag}{shooter_full}! {score_txt} für {club_call}! [like a sports commentator] {action_desc} aus {dist_words} Metern, unhaltbar für {gk_last}!",
                    f"[excited, shouts] {lead_tag}TOOR für {club_call}! {shooter_last} trifft zum {score_txt}! [like a sports commentator] Stark abgeschlossen aus {dist_words} Metern!",
                    f"[excited, shouts] DRIN! {brace_tag}{shooter_last}! {score_txt} für {club_call}! [like a sports commentator] {gk_last} ist ohne Abwehrchance!",
                    f"[excited, shouts] WAS FÜR EIN TREFFER! {shooter_full} erhöht auf {score_txt} für {club_call}!" if not is_go_ahead else f"[excited, shouts] FÜHRUNG! {shooter_full}! {score_txt} für {club_call} — da schlägt er ein!",
                    f"[excited, shouts] TOOR! {shooter_last} lässt {gk_last} keine Chance! {score_txt} für {club_call}!",
                    f"[excited, shouts] JA! {brace_tag}{shooter_last} netzt ein! {score_txt} für {club_call}! [like a sports commentator] Präziser {action_desc} aus {dist_words} Metern!",
                    (
                        f"[excited, shouts] TRAUMTOR! {shooter_full}! {score_txt} für {club_call}! [like a sports commentator] Aus {dist_words} Metern ins Netz!"
                        if (dist_m >= 18 or pb_type == "freekick")
                        else f"[excited, shouts] EISKALT! {shooter_full}! {score_txt} für {club_call}! [like a sports commentator] Aus {dist_words} Metern ins Netz!"
                    ),
                    f"[excited, shouts] TOOR! {score_txt} für {club_call}! {shooter_last} bleibt vor {gk_last} eiskalt!",
                ]
                goal_beat = gen_cands[variant % len(gen_cands)]
    else:
        save_cands = [
            f"[excited, shouts] GEHALTEN! {gk_last} pariert den {action_desc} von {shooter_last}!",
            f"[excited, shouts] GLANZLEISTUNG! {gk_last} fischt den {action_desc} von {shooter_last} raus!",
            f"[excited, shouts] STARK VON {gk_last.upper()}! Der {action_desc} von {shooter_last} ist abgewehrt!",
            f"[excited, shouts] KEIN VORBEIKOMMEN AN {gk_last.upper()}! Starke Abwehr gegen {shooter_last}!",
        ]
        goal_beat = save_cands[variant % len(save_cands)]

    if director_note and not note_in_setup:
        goal_beat = f"{goal_beat} — {director_note}"

    return {
        "setup_beat": setup_beat,
        "goal_beat": goal_beat,
        "t_goal_1": t_goal_1,
        "shooter": shooter_full,
        "gk": gk_last,
        "club": club_call,
        "score_txt": score_txt,
        "distance_words": dist_words,
        "action_desc": action_desc,
        "is_own_goal": is_own_goal,
        "is_equalizer": is_equalizer,
        "is_go_ahead": is_go_ahead,
        "is_comeback": is_comeback,
        "is_late_goal": is_late_goal,
        "director_note": director_note,
        "director_note_in_setup": note_in_setup,
        "director_energy": director_energy,
        "persona": persona,
        "is_rebound_goal": is_rebound_goal,
    }


def _probe_audio_duration_sec(path: Path, ffprobe_exe: str = "ffprobe") -> float:
    try:
        out = subprocess.check_output(
            [str(ffprobe_exe), "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
            text=True, stderr=subprocess.DEVNULL, timeout=10,
        ).strip()
        return float(out)
    except Exception:
        return 2.0


def synthesize_commentary_beat(
    raw_text: str,
    provider: str = "elevenlabs",
    voice_id: Optional[str] = None,
    model_id: Optional[str] = None,
    project_root: Optional[Path | str] = None,
    ffmpeg_exe: str = "ffmpeg",
    cache_dir: Optional[Path | str] = None,
) -> Tuple[Optional[Path], Optional[str], bool]:
    """
    Synthetisiert einen Kommentar-Beat mit SHA256-Cache (`com_<sha16>.wav`).
    Gibt `(wav_path, used_model, cache_hit)` zurück.
    """
    prov = str(provider or "none").strip().lower()
    if prov in ("none", "off", "false", "0", "") or not raw_text:
        return None, None, False

    root = _resolve_project_root(project_root)
    cdir = Path(cache_dir) if cache_dir is not None else (root / "assets" / "sfx" / "commentary_cache")
    cdir.mkdir(parents=True, exist_ok=True)

    eff_voice = (voice_id or os.environ.get("ELEVENLABS_VOICE_ID") or DEFAULT_VOICE_ID).strip()
    primary_model = (model_id or os.environ.get("ELEVENLABS_MODEL_ID") or DEFAULT_MODEL_ID).strip()

    if prov != "elevenlabs":
        return None, None, False

    api_key = os.environ.get("ELEVENLABS_API_KEY", "").strip()
    if not api_key:
        print("[CommentaryDirector] WARN: ELEVENLABS_API_KEY fehlt -> Fallback auf SFX-Only.", flush=True)
        return None, None, False

    model_chain: List[str] = []
    for m in (primary_model, "eleven_v3", "eleven_multilingual_v2"):
        if m and m not in model_chain:
            model_chain.append(m)
    voice_settings = {
        "stability": 0.32,
        "similarity_boost": 0.78,
        "style": 0.65,
        "use_speaker_boost": True,
    }
    voice_settings_key = json.dumps(voice_settings, sort_keys=True)

    for cand_model in model_chain:
        eff_text = apply_audio_tag_policy(raw_text, prov, cand_model)
        language_code = "de" if cand_model != "eleven_multilingual_v2" else None
        key_src = f"{prov}|{cand_model}|{eff_voice}|{eff_text}|{language_code or ''}|{voice_settings_key}"
        digest16 = hashlib.sha256(key_src.encode("utf-8")).hexdigest()[:16]
        wav_path = cdir / f"com_{digest16}.wav"
        if wav_path.is_file() and wav_path.stat().st_size > 0:
            return wav_path, cand_model, True

        url = f"https://api.elevenlabs.io/v1/text-to-speech/{eff_voice}?output_format=mp3_44100_128"
        request_payload: Dict[str, Any] = {
            "text": eff_text,
            "model_id": cand_model,
            "voice_settings": voice_settings,
        }
        if language_code is not None:
            request_payload["language_code"] = language_code
        payload = json.dumps(request_payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={
                "xi-api-key": api_key,
                "Content-Type": "application/json",
                "Accept": "audio/mpeg",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                mp3_bytes = resp.read()
        except urllib.error.HTTPError as he:
            if he.code in (400, 404, 422):
                print(f"[CommentaryDirector] Modell '{cand_model}' abgelehnt (HTTP {he.code}), versuche Fallback...", flush=True)
                continue
            print(f"[CommentaryDirector] WARN: ElevenLabs HTTP {he.code} -> Fallback auf SFX-Only.", flush=True)
            return None, None, False
        except Exception as exc:
            print(f"[CommentaryDirector] WARN: ElevenLabs Netzwerkfehler ({exc}) -> Fallback auf SFX-Only.", flush=True)
            return None, None, False

        tmp_mp3 = cdir / f"com_{digest16}.tmp.mp3"
        tmp_wav = cdir / f"com_{digest16}.tmp.wav"
        try:
            tmp_mp3.write_bytes(mp3_bytes)
            conv = subprocess.run(
                [str(ffmpeg_exe), "-nostdin", "-y", "-i", str(tmp_mp3), "-ar", "44100", "-ac", "2", str(tmp_wav)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30,
            )
            if conv.returncode != 0 or not tmp_wav.is_file():
                continue
            os.replace(tmp_wav, wav_path)
            return wav_path, cand_model, False
        finally:
            tmp_mp3.unlink(missing_ok=True)
            if tmp_wav.exists():
                tmp_wav.unlink(missing_ok=True)

    return None, None, False


def build_commentary_track(
    tl_act12: Dict[str, Any],
    total_dur: float,
    out_wav: Path | str,
    playbook: Optional[Dict[str, Any]] = None,
    provider: Optional[str] = None,
    voice_id: Optional[str] = None,
    model_id: Optional[str] = None,
    project_root: Optional[Path | str] = None,
    ffmpeg_exe: str = "ffmpeg",
    ffprobe_exe: str = "ffprobe",
    cache_dir: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """
    Erzeugt die synchrone 3-Akt-Kommentator-Spur (`commentary_wav`) aus `setup_beat` + `goal_beat`.
    Passt `setup_beat` per `atempo <= 1.18x` in das Zeitfenster vor `t_goal_1` ein oder droppt ihn bei Überlappung.
    """
    eff_provider = (provider or os.environ.get("OVERTURBO_TTS_PROVIDER") or "none").strip().lower()
    script = build_commentary_script(tl_act12, playbook=playbook, project_root=project_root)
    if eff_provider in ("none", "off", "false", "0", ""):
        return {"commentary_wav": None, "script": script, "provider": eff_provider, "model_used": None}

    goal_wav, model_used, goal_hit = synthesize_commentary_beat(
        script["goal_beat"],
        provider=eff_provider,
        voice_id=voice_id,
        model_id=model_id,
        project_root=project_root,
        ffmpeg_exe=ffmpeg_exe,
        cache_dir=cache_dir,
    )
    if goal_wav is None:
        return {"commentary_wav": None, "script": script, "provider": eff_provider, "model_used": None}

    t_goal_1 = float(script["t_goal_1"])

    def measure_goal_timing(wav_path: Path) -> Tuple[float, float, float]:
        start = round(max(0.0, t_goal_1 - 0.05), 3)
        duration = _probe_audio_duration_sec(wav_path, ffprobe_exe=ffprobe_exe)
        atempo = 1.0
        remaining_sec = max(0.5, float(total_dur) - start - 0.15)
        if duration > remaining_sec:
            atempo = round(min(1.12, duration / remaining_sec), 3)
        return start, duration, atempo

    goal_start, goal_dur, goal_atempo = measure_goal_timing(goal_wav)

    setup_wav: Optional[Path] = None
    setup_dur = 0.0
    setup_atempo = 1.0
    setup_kept = False
    setup_start = 0.15
    if script.get("setup_beat"):
        setup_wav, _, _ = synthesize_commentary_beat(
            script["setup_beat"],
            provider=eff_provider,
            voice_id=voice_id,
            model_id=model_used or model_id,
            project_root=project_root,
            ffmpeg_exe=ffmpeg_exe,
            cache_dir=cache_dir,
        )
        if setup_wav is not None:
            setup_dur = _probe_audio_duration_sec(setup_wav, ffprobe_exe=ffprobe_exe)
            avail = max(0.0, (t_goal_1 - 0.15) - 0.15)
            if setup_dur <= avail:
                setup_kept = True
            elif avail > 0.25 and (setup_dur / 1.18) <= avail:
                setup_atempo = round(min(1.18, setup_dur / avail), 3)
                setup_kept = True
            if setup_kept and script.get("is_rebound_goal"):
                setup_start = max(0.0, t_goal_1 - (setup_dur / setup_atempo) - 0.15)

    note_fallback_used = False
    if script.get("director_note_in_setup") and not setup_kept:
        note = str(script.get("director_note") or "").strip()
        if note:
            script["goal_beat"] = f"{script['goal_beat']} — {note}"
            script["director_note_in_setup"] = False
            goal_wav, model_used, goal_hit = synthesize_commentary_beat(
                script["goal_beat"],
                provider=eff_provider,
                voice_id=voice_id,
                model_id=model_used or model_id,
                project_root=project_root,
                ffmpeg_exe=ffmpeg_exe,
                cache_dir=cache_dir,
            )
            if goal_wav is None:
                return {
                    "commentary_wav": None,
                    "script": script,
                    "provider": eff_provider,
                    "model_used": model_used,
                    "director_note_fallback_failed": True,
                }
            goal_start, goal_dur, goal_atempo = measure_goal_timing(goal_wav)
            note_fallback_used = True

    out_p = Path(out_wav)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    eff_goal_dur = goal_dur / goal_atempo
    tot = round(float(total_dur), 3)

    cmd = [str(ffmpeg_exe), "-nostdin", "-y"]
    filter_parts: List[str] = []
    labels: List[str] = []
    idx = 0

    if setup_kept and setup_wav is not None:
        cmd += ["-i", str(setup_wav)]
        ch = ["aresample=44100", "aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo"]
        if setup_atempo > 1.001:
            ch.append(f"atempo={setup_atempo:.3f}")
        setup_delay_ms = int(round(setup_start * 1000))
        ch.append(f"adelay={setup_delay_ms}|{setup_delay_ms}")
        filter_parts.append(f"[{idx}:a]{','.join(ch)}[_s]")
        labels.append("[_s]")
        idx += 1

    cmd += ["-i", str(goal_wav)]
    delay_g_ms = int(round(goal_start * 1000))
    ch_g = ["aresample=44100", "aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo"]
    if goal_atempo > 1.001:
        ch_g.append(f"atempo={goal_atempo:.3f}")
    if delay_g_ms > 0:
        ch_g.append(f"adelay={delay_g_ms}|{delay_g_ms}")
    filter_parts.append(f"[{idx}:a]{','.join(ch_g)}[_g]")
    labels.append("[_g]")

    if len(labels) == 1:
        filter_parts.append(f"{labels[0]}apad=whole_dur={tot:.3f},atrim=0:{tot:.3f}[_vo]")
    else:
        filter_parts.append(f"{''.join(labels)}amix=inputs=2:duration=longest:normalize=0,apad=whole_dur={tot:.3f},atrim=0:{tot:.3f}[_vo]")

    cmd += ["-filter_complex", ";".join(filter_parts), "-map", "[_vo]", "-ar", "44100", "-ac", "2", str(out_p)]
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30)
    if r.returncode != 0 or not out_p.is_file():
        return {"commentary_wav": None, "script": script, "provider": eff_provider, "model_used": model_used}

    return {
        "commentary_wav": out_p,
        "script": script,
        "provider": eff_provider,
        "model_used": model_used,
        "goal_cache_hit": goal_hit,
        "setup_kept": setup_kept,
        "setup_dur_sec": round(setup_dur, 3),
        "setup_atempo": setup_atempo,
        "setup_start_sec": round(setup_start, 3),
        "goal_dur_sec": round(eff_goal_dur, 3),
        "goal_atempo": goal_atempo,
        "goal_start_sec": goal_start,
        "director_note_fallback_used": note_fallback_used,
    }


def _formation_to_german_words(formation: str) -> str:
    parts = [int(p) for p in re.findall(r"\d+", str(formation or "4-3-3"))]
    if not parts:
        parts = [4, 3, 3]
    return "-".join(number_to_german_words(n).capitalize() for n in parts)


def _format_german_name_list(
    player_ids: List[str],
    pron: Dict[str, Dict[str, str]],
    project_root: Optional[Path | str] = None,
) -> str:
    names = [resolve_player_pronunciation(pid, None, pron, project_root)[1] for pid in player_ids if pid]
    if not names:
        return ""
    if len(names) == 1:
        return names[0]
    return ", ".join(names[:-1]) + f" und {names[-1]}"


def build_lineup_commentary_script(
    club_id: str,
    squad: Dict[str, Any],
    is_home: bool = True,
    project_root: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """
    Erzeugt exakt 4 taktische Lineup-Beats (`gk_intro`, `defense`, `midfield`, `attack`)
    mit deutscher Formations-Aussprache, "und"-Verknüpfung und `pronunciation.json`.
    """
    pron = load_pronunciation_dict(project_root)
    club_call = resolve_club_callout(club_id, pron)
    club_nom = ("der " + club_call[4:]) if club_call.startswith("den ") else club_call

    formation_str = str(squad.get("formation") or "4-3-3").strip()
    form_words = _formation_to_german_words(formation_str)

    gk_pid = str(squad.get("gk") or "").strip()
    _, gk_last = resolve_player_pronunciation(gk_pid, None, pron, project_root)

    defs = list(squad.get("defense") or [])
    mids = list(squad.get("midfield") or [])
    atts = list(squad.get("attack") or [])

    def_count = len(defs)
    if def_count == 3:
        def_prefix = "In der Dreierkette"
    elif def_count == 4:
        def_prefix = "In der Viererkette"
    elif def_count == 5:
        def_prefix = "In der Fünferkette"
    else:
        def_prefix = "In der Abwehr"

    def_list = _format_german_name_list(defs, pron, project_root)
    mid_list = _format_german_name_list(mids, pron, project_root)
    att_list = _format_german_name_list(atts, pron, project_root)

    if is_home:
        b1 = f"[calm, composed sports presenter] So startet {club_nom} im {form_words}. Im Tor: {gk_last}."
        b3 = f"[calm, composed sports presenter] Davor im Mittelfeld: {mid_list}."
    else:
        b1 = f"[calm, composed sports presenter] Und so beginnt {club_nom} im {form_words}. Im Tor: {gk_last}."
        b3 = f"[calm, composed sports presenter] Im Mittelfeld: {mid_list}."

    b2 = f"[calm, composed sports presenter] {def_prefix}: {def_list}."
    if len(atts) <= 1:
        b4 = f"[calm, composed sports presenter] Und ganz vorne in der Spitze: {att_list}."
    else:
        b4 = f"[calm, composed sports presenter] Und vorne im Sturm: {att_list}."

    return {
        "club_id": club_id,
        "club": club_nom,
        "formation": formation_str,
        "formation_words": form_words,
        "gk": gk_last,
        "beats": {
            "gk_intro": b1,
            "defense": b2,
            "midfield": b3,
            "attack": b4,
        },
        "beat_order": ["gk_intro", "defense", "midfield", "attack"],
    }


def compute_lineup_view_timings(
    beat_durations: Dict[str, float],
    pad_gk: float = 0.55,
    pad_def: float = 0.70,
    pad_mid: float = 0.70,
    pad_att: float = 0.80,
    side_sec: float = 3.5,
    intro_lead: float = 0.10,
) -> Dict[str, Any]:
    """
    Berechnet `view1_sec` (`front_view`: alle 4 Beats inkl. Atempausen) und `view2_sec` (`side_view`: 3.5 s Taktik-Überblick).
    """
    d_gk = float(beat_durations.get("gk_intro", 2.5))
    d_def = float(beat_durations.get("defense", 2.8))
    d_mid = float(beat_durations.get("midfield", 2.5))
    d_att = float(beat_durations.get("attack", 2.2))

    gk_s = round(intro_lead, 3)
    gk_e = round(gk_s + d_gk, 3)
    def_s = round(gk_e + pad_gk, 3)
    def_e = round(def_s + d_def, 3)
    mid_s = round(def_e + pad_def, 3)
    mid_e = round(mid_s + d_mid, 3)
    att_s = round(mid_e + pad_mid, 3)
    att_e = round(att_s + d_att, 3)

    front_sec = round(att_e + pad_att, 3)
    side_dur = round(float(side_sec), 3)
    return {
        "view1_sec": front_sec,
        "view2_sec": side_dur,
        "front_sec": front_sec,
        "side_sec": side_dur,
        "t_view_switch": front_sec,
        "total_dur": round(front_sec + side_dur, 3),
        "beat_windows": {
            "gk_intro": {"start_sec": gk_s, "end_sec": gk_e},
            "defense": {"start_sec": def_s, "end_sec": def_e},
            "midfield": {"start_sec": mid_s, "end_sec": mid_e},
            "attack": {"start_sec": att_s, "end_sec": att_e},
        },
    }


def build_lineup_commentary_track(
    club_scripts: List[Dict[str, Any]],
    out_wav: Path | str,
    provider: Optional[str] = None,
    voice_id: Optional[str] = None,
    model_id: Optional[str] = None,
    project_root: Optional[Path | str] = None,
    ffmpeg_exe: str = "ffmpeg",
    ffprobe_exe: str = "ffprobe",
    cache_dir: Optional[Path | str] = None,
    pad_gk: float = 0.55,
    pad_def: float = 0.70,
    pad_mid: float = 0.70,
    pad_att: float = 0.80,
    side_sec: float = 3.5,
) -> Dict[str, Any]:
    """
    Synthetisiert alle 4 (bzw. 8) Lineup-Beats über den SHA256-Cache und baut daraus eine
    sequenzielle Voiceover-Spur: komplett `front_view` (4 Beats + Atempausen) -> `3.5 s` `side_view`.
    """
    eff_provider = (provider or os.environ.get("OVERTURBO_TTS_PROVIDER") or "none").strip().lower()
    if eff_provider in ("none", "off", "false", "0", ""):
        return {"commentary_wav": None, "provider": "none", "timings": [], "view_switches": [], "total_dur": 0.0}

    placed: List[Tuple[Path, float, float]] = []
    view_switches: List[float] = []
    team_timings: List[Dict[str, Any]] = []
    cursor = 0.0
    model_used: Optional[str] = None
    pauses = {"gk_intro": pad_gk, "defense": pad_def, "midfield": pad_mid, "attack": pad_att}

    for t_idx, sc in enumerate(club_scripts):
        if t_idx > 0:
            view_switches.append(round(cursor, 3))
        durs: Dict[str, float] = {}
        cursor = round(cursor + 0.10, 3)

        for key in sc["beat_order"]:
            wav_p, mod, hit = synthesize_commentary_beat(
                sc["beats"][key],
                provider=eff_provider,
                voice_id=voice_id,
                model_id=model_id,
                project_root=project_root,
                ffmpeg_exe=ffmpeg_exe,
                cache_dir=cache_dir,
            )
            if wav_p is None:
                return {"commentary_wav": None, "provider": eff_provider, "timings": [], "view_switches": [], "total_dur": 0.0}
            model_used = model_used or mod
            bd = _probe_audio_duration_sec(wav_p, ffprobe_exe=ffprobe_exe)
            durs[key] = bd
            placed.append((wav_p, round(cursor, 3), bd))
            cursor = round(cursor + bd + pauses.get(key, 0.70), 3)

        # Nach Beat 4 (`attack`) + 0.80 s Auskling-Pause -> Schnitt auf `side_view` (3.5 s ohne VO)
        t_side_sw = round(cursor, 3)
        view_switches.append(t_side_sw)
        cursor = round(cursor + float(side_sec), 3)
        team_timings.append(
            compute_lineup_view_timings(
                durs, pad_gk=pad_gk, pad_def=pad_def, pad_mid=pad_mid, pad_att=pad_att, side_sec=side_sec
            )
        )

    tot = round(max(1.0, cursor), 3)
    out_p = Path(out_wav)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(ffmpeg_exe), "-nostdin", "-y"]
    fparts: List[str] = []
    lbls: List[str] = []
    for i, (wp, st_sec, _) in enumerate(placed):
        cmd += ["-i", str(wp)]
        ms = int(round(st_sec * 1000))
        ch = ["aresample=44100", "aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo"]
        if ms > 0:
            ch.append(f"adelay={ms}|{ms}")
        fparts.append(f"[{i}:a]{','.join(ch)}[_b{i}]")
        lbls.append(f"[_b{i}]")
    fparts.append(f"{''.join(lbls)}amix=inputs={len(lbls)}:duration=longest:normalize=0,apad=whole_dur={tot:.3f},atrim=0:{tot:.3f}[_vo]")
    cmd += ["-filter_complex", ";".join(fparts), "-map", "[_vo]", "-ar", "44100", "-ac", "2", str(out_p)]
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=45)
    if r.returncode != 0 or not out_p.is_file():
        return {"commentary_wav": None, "provider": eff_provider, "model_used": model_used, "timings": team_timings}

    return {
        "commentary_wav": out_p,
        "provider": eff_provider,
        "model_used": model_used,
        "timings": team_timings,
        "view_switches": view_switches,
        "total_dur": tot,
    }
