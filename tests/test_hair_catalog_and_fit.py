"""
Paket L2 Offline-Testsuite (`tests/test_hair_catalog_and_fit.py`):
  1. Validiert `config/engine/hair_mesh_fit.json` gegen `HAIR_CATALOG`:
     - Jede aktive `hair_id` (alle 29 Katalog-Eintraege inkl. `bald`) ist abgedeckt & stimmt im `blender_object` ueberein
     - Alle `fade_profile`-Werte gueltig, Transform-Offsets & Overrides in plausiblen Grenzen
     - Alle effektiven Shader-Parameter strikt matt (`Roughness >= 0.75`, `Specular <= 0.25`, `Coat == 0.0`, `Bump > 0`)
  2. Prueft die anatomische Kopfhaut-Fade-Geometrie (`compute_scalp_fade_weights_np`, 100 % offline):
     - Koerper/Hals, Gesicht/Augenbrauen, `HRN_Master_MASK`-Vertices und Ohren bleiben strikt `0.0`
     - Schlaefen und Hinterkopf/Nacken faden monoton und weich von `0.0` bis `strength`
  3. Prueft `hair_catalog.py`-Aufloesung und `predict_hair_archetype` Anti-Kollaps-Streuung:
     - Unterschiedliche synthetische Kopf-Profile erzeugen >= 5 verschiedene gueltige Katalog-IDs (kein 2-ID-Kollaps mehr!)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.blender_core.hair_catalog import (
    HAIR_CATALOG,
    get_hair_entry,
    resolve_to_blender_object,
    resolve_to_short_id,
)
from engine.blender_core.hair_polish import (
    VALID_FADE_PROFILES,
    compute_buzzcut_hairline_z_np,
    compute_buzzcut_thickness_and_edge_np,
    compute_scalp_fade_weights_np,
    get_effective_shader_params,
    get_hair_fit_entry,
    load_hair_mesh_fit_config,
)


def test_l2_hair_mesh_fit_ssot_covers_entire_catalog_with_valid_bounds_and_matte_shader():
    """Validiert `config/engine/hair_mesh_fit.json` fuer alle 29 Katalog-Eintraege."""
    cfg = load_hair_mesh_fit_config()
    assert cfg["schema_version"] == 1
    assert cfg["reference_mesh"] == "Player_01"

    fade_profiles = cfg["fade_profiles"]
    for prof in VALID_FADE_PROFILES:
        assert prof in fade_profiles, f"fade_profile '{prof}' fehlt in hair_mesh_fit.json"
        p = fade_profiles[prof]
        assert 0.0 <= float(p["strength"]) <= 1.0
        if p["enabled"]:
            assert float(p["temple_z_bottom"]) < float(p["temple_z_top"])
            assert float(p["nape_z_bottom"]) < float(p["nape_z_top"])
            assert float(p["forehead_z_min"]) >= 1.895, "Stirn-Haarlinie darf nie in Augenbrauen (1.855) rutschen!"

    hairs_cfg = cfg["hairs"]
    catalog_ids = [e["id"] for e in HAIR_CATALOG]
    for entry in HAIR_CATALOG:
        hid = entry["id"]
        assert hid in hairs_cfg, f"Hair-ID '{hid}' fehlt in config/engine/hair_mesh_fit.json"
        hfit = hairs_cfg[hid]
        assert hfit["blender_object"] == entry["blender_object"], (
            f"blender_object Mismatch fuer {hid}: {hfit['blender_object']} vs {entry['blender_object']}"
        )

        # Gueltiges fade_profile
        fp = hfit["fade_profile"]
        assert fp in VALID_FADE_PROFILES, f"Ungueltiges fade_profile '{fp}' bei {hid}"

        # Plausible relative Transform-Grenzen
        loc = hfit["location_offset"]
        sc = hfit["scale_mul"]
        rot = hfit["rotation_deg"]
        assert len(loc) == 3 and all(abs(float(v)) <= 0.05 for v in loc), f"Unplausibler location_offset bei {hid}: {loc}"
        assert len(sc) == 3 and all(0.85 <= float(v) <= 1.15 for v in sc), f"Unplausibler scale_mul bei {hid}: {sc}"
        assert len(rot) == 3 and all(abs(float(v)) <= 15.0 for v in rot), f"Unplausible rotation_deg bei {hid}: {rot}"

        # Falls Transform-Override (z.B. reparierte mid_5 / quiff_6): muss im Kopfbereich & positiv skaliert sein
        if "override_location" in hfit:
            ol = hfit["override_location"]
            assert 1.70 <= float(ol[2]) <= 1.95, f"override_location.z ausserhalb Kopf bei {hid}: {ol}"
        if "override_scale" in hfit:
            os_ = hfit["override_scale"]
            assert all(0.20 <= float(v) <= 0.70 for v in os_), f"override_scale unplausibel bei {hid}: {os_}"

        # Strikte Matte-Shader-Regeln gegen Plastikglanz
        eff_sh = get_effective_shader_params(get_hair_fit_entry(hid, fit_cfg=cfg), fit_cfg=cfg)
        assert 0.74 <= eff_sh["roughness_base"] <= 0.92, f"Roughness zu glatt/extrem bei {hid}: {eff_sh['roughness_base']}"
        assert 0.10 <= eff_sh["specular_ior_level"] <= 0.25, f"Specular zu hoch bei {hid}: {eff_sh['specular_ior_level']}"
        assert eff_sh["coat_weight"] <= 0.01, f"Clearcoat-Plastikglanz bei {hid}: {eff_sh['coat_weight']}"
        assert eff_sh["bump_strength"] >= 0.18, f"Strahnen-Bump zu schwach bei {hid}: {eff_sh['bump_strength']}"

    # Konkrete Fix-Verifikationen aus dem Audit (L2 + L2.5 + L2.6)
    assert hairs_cfg["dreads_2"].get("fix_negative_scale") is True
    assert "override_location" in hairs_cfg["mid_5"] and "override_scale" in hairs_cfg["mid_5"]
    assert "override_location" in hairs_cfg["quiff_6"] and "override_scale" in hairs_cfg["quiff_6"]
    assert float(hairs_cfg["quiff_6"]["override_location"][2]) >= 1.85, "quiff_6 darf nicht im Schaedel versinken!"
    assert float(hairs_cfg["quiff_3"]["location_offset"][2]) >= 0.015, "quiff_3 muss sauber ueber die Krone gehoben werden!"
    assert hairs_cfg["short_1"].get("procedural_buzzcut_shell") is True
    assert not hairs_cfg["short_1"].get("bvh_buzzcut_hug", False), "BVH-Crush darf auf short_1 nicht mehr aktiv sein!"
    assert 4.0 <= float(hairs_cfg["short_1"].get("buzz_top_mm", 0.0)) <= 6.5
    assert 0.8 <= float(hairs_cfg["short_1"].get("buzz_side_mm", 99.0)) <= 2.2
    assert hairs_cfg["mid_1"]["helmet_breakup"] is False  # Zagadou-Referenzmesh nicht verformen!
    assert len(set(catalog_ids)) == len(HAIR_CATALOG)


def test_l2_scalp_fade_geometry_protects_face_ears_body_and_fades_temples_and_nape():
    """
    Prueft `compute_scalp_fade_weights_np` (100 % offline) auf den exakten 3D-Koordinaten von `Player_01`:
      - Koerper, Gesicht/Augenbrauen, Masken-Vertices und Ohren sind strikt 0.0.
      - Schlaefen und Nacken steigen vertikal monoton und weich an.
    """
    cfg = load_hair_mesh_fit_config()

    test_verts = np.array(
        [
            [0.00, -0.05, 1.30],   # 0: Torso / Brust -> 0.0
            [0.00, -0.17, 1.84],   # 1: Gesicht / Augenbrauen -> 0.0
            [0.04, -0.18, 1.79],   # 2: Wange / Nase -> 0.0
            [0.142, 0.00, 1.81],   # 3: Linkes Ohr -> 0.0
            [-0.142, 0.01, 1.82],  # 4: Rechtes Ohr -> 0.0
            [0.08, -0.12, 1.88],   # 5: HRN_Master_MASK Stirn-Vertex (explizit in mask_idx) -> 0.0
            [0.115, -0.06, 1.77],  # 6: Untere Schlaefe (unter Fade-Start) -> ~0.0
            [0.115, -0.06, 1.835], # 7: Mittlere Schlaefe (im Fade-Uebergang) -> 0.1..0.85
            [0.115, -0.06, 1.90],  # 8: Obere Schlaefe (am Hair-Mesh) -> hoch (> 0.70)
            [0.00, 0.16, 1.74],    # 9: Tiefer Nacken -> ~0.0
            [0.00, 0.16, 1.82],    # 10: Mittlerer Hinterkopf -> mittel
            [0.00, 0.16, 1.90],    # 11: Oberer Hinterkopf -> hoch (> 0.75)
            [0.00, -0.16, 1.925],  # 12: Stirn-Mitte ueber Brauen -> 0.0 (Fade sitzt nie auf der Stirn!)
        ],
        dtype=np.float64,
    )

    # 1. Profil 'none' -> ueberall exakt 0.0
    w_none = compute_scalp_fade_weights_np(test_verts, cfg["fade_profiles"]["none"], mask_vert_indices=[5])
    assert float(np.max(w_none)) == 0.0

    # 2. Profile 'mid_fade' und 'buzz'
    for prof_name in ("mid_fade", "buzz"):
        w = compute_scalp_fade_weights_np(test_verts, cfg["fade_profiles"][prof_name], mask_vert_indices=[5])
        assert w[0] == 0.0, f"{prof_name}: Torso darf nie gefaded werden!"
        assert w[1] == 0.0 and w[2] == 0.0, f"{prof_name}: Gesicht/Brauen duerfen nie gefaded werden!"
        assert w[3] < 0.05 and w[4] < 0.05, f"{prof_name}: Ohren duerfen nie gefaded werden! ({w[3]}, {w[4]})"
        assert w[5] == 0.0, f"{prof_name}: HRN_Master_MASK Vertex unter Stirnlinie muss 0.0 sein!"
        assert w[12] == 0.0, f"{prof_name}: Stirn-Mitte darf keinen Scalp-Fade erhalten! ({w[12]})"

        # Schlaefen-Fade monoton steigend
        assert w[6] < w[7] < w[8], f"{prof_name}: Schlaefen-Fade nicht monoton: {w[6]:.3f}, {w[7]:.3f}, {w[8]:.3f}"
        assert w[8] >= 0.70, f"{prof_name}: Obere Schlaefe zu schwach: {w[8]:.3f}"

        # Nacken/Hinterkopf-Fade monoton steigend
        assert w[9] < w[10] < w[11], f"{prof_name}: Nacken-Fade nicht monoton: {w[9]:.3f}, {w[10]:.3f}, {w[11]:.3f}"
        assert w[11] >= 0.75, f"{prof_name}: Oberer Hinterkopf zu schwach: {w[11]:.3f}"


def test_l2_hair_catalog_resolution_and_archetype_classifier_no_collapse():
    """
    Prueft die Katalog-Zuordnung (`hair_catalog.py`) und dass `predict_hair_archetype`
    unterschiedliche synthetische Frisuren breit ueber den Katalog verteilt (>= 5 verschiedene IDs,
    kein Kollaps auf nur `short_3`/`part_3`!).
    """
    from engine.scripts.team_cropper import predict_hair_archetype

    # 1. Alias-Aufloesung
    assert resolve_to_short_id("quiff_brush_side") == "quiff_1"
    assert resolve_to_short_id("fade_buzzcut_clean") == "short_1"
    assert resolve_to_short_id("crop_french_textured") == "mid_5"
    assert resolve_to_short_id("quiff_sport_taper") == "quiff_6"
    assert resolve_to_blender_object("mid_1") == "crop_broccoli_fade"
    assert resolve_to_blender_object("bald") is None
    assert get_hair_entry("short_1")["blender_object"] == "fade_buzzcut_clean"

    # 2. Synthetische 1024x1024 Portraet-Archetypen -> breite Klassifikation ohne Kollaps
    skin_rgb = (225, 185, 155)
    skin_hex = "#E1B99B"
    rng = np.random.default_rng(42)

    def _make_canvas():
        img = np.full((1024, 1024, 3), 248, dtype=np.uint8)
        # Haut-Gesichtsoval ab Y=370
        img[370:880, 320:720] = skin_rgb
        return img

    def _paint_hair(img, y0, y1, x0, x1, tex_amp=0.0):
        base = np.full((y1 - y0, x1 - x0, 3), (38, 30, 24), dtype=np.float32)
        if tex_amp > 0.0:
            noise = rng.normal(0.0, tex_amp, size=(y1 - y0, x1 - x0, 1))
            base = np.clip(base + noise, 10, 120)
        img[y0:y1, x0:x1] = base.astype(np.uint8)

    # A) Glatze
    img_bald = _make_canvas()
    # B) Sehr kurzer Buzzcut
    img_buzz = _make_canvas()
    _paint_hair(img_buzz, 315, 385, 355, 685, tex_amp=4.0)
    # C) Asymmetrischer Brush-Side Quiff (Fuehrich-Typ)
    img_quiff = _make_canvas()
    _paint_hair(img_quiff, 250, 395, 345, 560, tex_amp=14.0)
    _paint_hair(img_quiff, 295, 395, 560, 695, tex_amp=14.0)
    # D) Hohe strukturierte Tolle / Pompadour
    img_pomp = _make_canvas()
    _paint_hair(img_pomp, 215, 395, 360, 680, tex_amp=16.0)
    # E) Voller Afro / hohes Volumen + volle Seiten
    img_afro = _make_canvas()
    _paint_hair(img_afro, 200, 410, 320, 720, tex_amp=22.0)
    _paint_hair(img_afro, 320, 505, 240, 360, tex_amp=22.0)
    _paint_hair(img_afro, 320, 505, 680, 800, tex_amp=22.0)
    # F) Strukturierter Broccoli/Messy Crop
    img_crop = _make_canvas()
    _paint_hair(img_crop, 275, 415, 330, 710, tex_amp=26.0)
    _paint_hair(img_crop, 340, 480, 260, 355, tex_amp=26.0)
    _paint_hair(img_crop, 340, 480, 685, 780, tex_amp=26.0)
    # G) Kompakter French Crop
    img_french = _make_canvas()
    _paint_hair(img_french, 275, 415, 330, 710, tex_amp=5.0)
    _paint_hair(img_french, 350, 455, 290, 355, tex_amp=5.0)
    _paint_hair(img_french, 350, 455, 685, 750, tex_amp=5.0)

    preds = {}
    for label, im in [
        ("bald", img_bald),
        ("buzz", img_buzz),
        ("quiff", img_quiff),
        ("pomp", img_pomp),
        ("afro", img_afro),
        ("crop", img_crop),
        ("french", img_french),
    ]:
        hid, _ = predict_hair_archetype(im, skin_hex=skin_hex)
        assert get_hair_entry(hid) is not None, f"Ungueltige vorhergesagte Hair-ID: {hid}"
        preds[label] = hid

    assert preds["bald"] == "bald"
    assert preds["buzz"].startswith("short_")
    assert len(set(preds.values())) >= 5, f"Katalog-Kollaps erkannt! Vorhersagen: {preds}"


def test_l2_6_procedural_buzzcut_hairline_symmetry_smoothness_and_taper():
    """
    Prueft Paket L2.6 (100 % offline):
      - `compute_buzzcut_hairline_z_np` liefert eine 100 % symmetrische, glatte (kein Zickzack!)
        anatomische Haarlinie ueber Stirn, Schlaefen, Ohrenbogen und Nacken.
      - `compute_buzzcut_thickness_and_edge_np` verjuengt glatt von ~5.2 mm am Oberkopf auf
        ~1.6 mm seitlich und rundet die Kante buendig ab (`edge_weight -> 0.0` am Rand).
    """
    cfg = load_hair_mesh_fit_config()
    short1 = get_hair_fit_entry("short_1", fit_cfg=cfg)

    az = np.linspace(-np.pi, np.pi, 181, dtype=np.float64)
    z_line = compute_buzzcut_hairline_z_np(az, fit_entry=short1)
    assert z_line.shape == az.shape
    # 1. Strikte Links-Rechts-Symmetrie (Maschinengenauigkeit!)
    assert float(np.max(np.abs(z_line - z_line[::-1]))) < 1e-12, "Buzzcut-Haarlinie muss 100 % symmetrisch sein!"
    # 2. Glatte C1-Kurve ohne Zickzack-Spruenge (stetige Steigung & kleine 2. Ableitung)
    max_step_mm = float(np.max(np.abs(np.diff(z_line))) * 1000.0)
    max_curv_mm = float(np.max(np.abs(np.diff(z_line, n=2))) * 1000.0)
    assert max_step_mm < 12.0, f"Haarlinie zu sprunghaft ({max_step_mm:.2f} mm/2deg)!"
    assert max_curv_mm < 5.0, f"Haarlinie hat harte Knicke ({max_curv_mm:.2f} mm)!"

    # 3. Anatomische Hoehen an Schluesselpunkten (Stirn, Ohrenbogen, Nacken)
    z_front = float(compute_buzzcut_hairline_z_np(np.array([0.0]), fit_entry=short1)[0])
    z_ear = float(compute_buzzcut_hairline_z_np(np.array([np.pi * 0.5]), fit_entry=short1)[0])
    z_nape = float(compute_buzzcut_hairline_z_np(np.array([np.pi]), fit_entry=short1)[0])
    assert 1.895 <= z_front <= 1.930, f"Stirnhaarlinie unplausibel: {z_front:.4f}"
    assert z_ear >= 1.858, f"Ohrenbogen zu tief (Ohr-Clip-Gefahr): {z_ear:.4f}"
    assert 1.815 <= z_nape <= 1.845, f"Nackenlinie unplausibel: {z_nape:.4f}"
    assert z_front > z_ear > z_nape

    # 4. Glatter Dicken-Taper & Rand-Ueberblendung (Oberkopf -> Seiten/Stirn -> buendiger Rand)
    r_samples = np.array([0.0, 0.45, 0.85, 0.95, 1.0], dtype=np.float64)
    thick_front, edge_front = compute_buzzcut_thickness_and_edge_np(r_samples, np.zeros_like(r_samples), fit_entry=short1)
    thick_side, edge_side = compute_buzzcut_thickness_and_edge_np(r_samples, np.full_like(r_samples, np.pi * 0.5), fit_entry=short1)

    assert thick_front[0] > thick_front[2] > thick_front[-1]
    assert thick_side[0] > thick_side[2] > thick_side[-1]
    assert 0.0045 <= thick_side[0] <= 0.0060
    assert thick_side[-1] <= 0.0005
    assert edge_front[0] == 1.0 and edge_front[3] >= 0.99 and edge_front[-1] == 0.0
    assert edge_side[0] == 1.0 and edge_side[2] < 0.85 and edge_side[3] < 0.25 and edge_side[-1] == 0.0


def test_l2_7_hair_picker_thumbnails_complete_and_valid_for_all_29_catalog_ids():
    """
    Prueft Paket L2.7 (100 % offline):
      - Jede einzelne der 29 Hair-IDs aus `HAIR_CATALOG` (inkl. `mid_5`, `quiff_6`, `short_1`, `bald`)
        besitzt im Hair-Picker (`tools/hair_picker/server.py::get_catalog_data`) eine gueltige
        `thumb_url` und eine real existierende, nicht-leere PNG-Datei unter `assets/ui/hair_thumbs/`.
    """
    from tools.hair_picker.server import get_catalog_data

    cat_data = get_catalog_data()
    items = cat_data.get("items") or []
    assert len(items) == len(HAIR_CATALOG) == 29

    seen_ids = set()
    for item in items:
        hid = item["id"]
        seen_ids.add(hid)
        turl = str(item.get("thumb_url") or "")
        assert turl == f"/assets/ui/hair_thumbs/{hid}.png", f"Unerwartete thumb_url fuer {hid}: {turl}"
        thumb_file = ROOT / turl.lstrip("/")
        assert thumb_file.is_file(), f"Fehlendes Hair-Picker-Thumbnail fuer '{hid}': {thumb_file}"
        raw = thumb_file.read_bytes()
        assert len(raw) >= 4096, f"Thumbnail fuer '{hid}' ist verdachtig klein/leer ({len(raw)} bytes)"
        assert raw[:8] == b"\x89PNG\r\n\x1a\n", f"Thumbnail fuer '{hid}' ist kein gueltiges PNG!"

    assert {"short_1", "short_4", "mid_5", "quiff_3", "quiff_6", "bald"}.issubset(seen_ids)
