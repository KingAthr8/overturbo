"""
SSOT Hair Archetypes Catalog for OverTurbo.
Contains all 26 ready-to-use 3D hair models in player.blend with human-friendly
canonical short IDs (e.g. short_1, mid_1, quiff_1, part_1, afro_1, dreads_1, bald),
category grouping, descriptions, and backward-compatible alias lookups.
"""

from typing import Any, Dict, List, Optional

HAIR_CATEGORIES: List[Dict[str, str]] = [
    {"key": "all", "label": "Alle Frisuren"},
    {"key": "short", "label": "Kurz & Fade"},
    {"key": "mid", "label": "Mittel & Crop"},
    {"key": "quiff", "label": "Tolle & Pompadour"},
    {"key": "part", "label": "Scheitel & Glatt"},
    {"key": "afro", "label": "Afro & Kringel"},
    {"key": "dreads", "label": "Dreads & Lang"},
    {"key": "bald", "label": "Glatze"},
]

HAIR_CATALOG: List[Dict[str, Any]] = [
    # -------------------------------------------------------------
    # 01_SHORT_FADE
    # -------------------------------------------------------------
    {
        "id": "short_1",
        "blender_object": "fade_buzzcut_clean",
        "category": "short",
        "category_label": "Kurz & Fade",
        "name": "Buzzcut Clean",
        "desc": "Ultrakurzer Fade mit sauberem Stirn-Lineup",
        "aliases": ["fade_buzzcut_clean", "fade_buzzcut", "buzzcut", "fade_high_tight", "bd_hair_04", "hair16", "s1"]
    },
    {
        "id": "short_2",
        "blender_object": "fade_box_crop",
        "category": "short",
        "category_label": "Kurz & Fade",
        "name": "Box Crop Fade",
        "desc": "Eckiger Flat-Top Brush Cut mit Taper",
        "aliases": ["fade_box_crop", "fade_textured_crop", "box_crop", "bd_hair_08", "hair20", "s2"]
    },
    {
        "id": "short_3",
        "blender_object": "fade_crew_caesar",
        "category": "short",
        "category_label": "Kurz & Fade",
        "name": "Crew Caesar Cut",
        "desc": "Caesar Cut mit gerader Fransenlinie",
        "aliases": ["fade_crew_caesar", "caesar_cut", "crew_cut", "bd_hair_11", "hair23", "s3"]
    },
    {
        "id": "short_4",
        "blender_object": "fade_receding_veteran",
        "category": "short",
        "category_label": "Kurz & Fade",
        "name": "Receding Veteran",
        "desc": "Reife Geheimratsecken / Halbglatze",
        "aliases": ["fade_receding_veteran", "fade_receding", "bald_fade", "receding", "bd_hair_13", "hair25", "s4"]
    },
    {
        "id": "short_5",
        "blender_object": "hair09",
        "category": "short",
        "category_label": "Kurz & Fade",
        "name": "Classic Short Buzz",
        "desc": "Klassischer runder Millimeterschnitt",
        "aliases": ["hair09", "hair9", "s5"]
    },
    {
        "id": "short_6",
        "blender_object": "hair12",
        "category": "short",
        "category_label": "Kurz & Fade",
        "name": "Compact Sport Cut",
        "desc": "Kompakter athletischer Kurzhaarschnitt",
        "aliases": ["hair12", "s6"]
    },

    # -------------------------------------------------------------
    # 02_TEXTURED_CROP
    # -------------------------------------------------------------
    {
        "id": "mid_1",
        "blender_object": "crop_broccoli_fade",
        "category": "mid",
        "category_label": "Mittel & Crop",
        "name": "Broccoli Locken-Fade",
        "desc": "Trendiger Broccoli-Cut mit Locken-Deckhaar (Keke Topp)",
        "aliases": ["crop_broccoli_fade", "crop_broccoli", "broccoli", "broccoli_cut", "topp_hair", "bd_hair_07", "hair19", "m1"]
    },
    {
        "id": "mid_2",
        "blender_object": "crop_forward_mop",
        "category": "mid",
        "category_label": "Mittel & Crop",
        "name": "Forward Mop Fringe",
        "desc": "Dichter fransiger Pony nach vorne (Wirtz / Yamal)",
        "aliases": ["crop_forward_mop", "crop_forward_fringe", "mop_fringe", "forward_fringe", "bd_hair_03", "hair15", "hair01", "hair1", "hair03", "hair3", "m2"]
    },
    {
        "id": "mid_3",
        "blender_object": "crop_messy_texture",
        "category": "mid",
        "category_label": "Mittel & Crop",
        "name": "Messy Spikes Crop",
        "desc": "Strukturierte fransige Spikes mit Fade",
        "aliases": ["crop_messy_texture", "crop_messy_spikes", "messy_texture", "messy_spikes", "bd_hair_10", "hair22", "m3"]
    },
    {
        "id": "mid_4",
        "blender_object": "hair10",
        "category": "mid",
        "category_label": "Mittel & Crop",
        "name": "Curly Mop Classic",
        "desc": "Voluminöser Locken-Deckel (Keke Topp Legacy)",
        "aliases": ["hair10", "m4"]
    },
    {
        "id": "mid_5",
        "blender_object": "crop_french_textured",
        "category": "mid",
        "category_label": "Mittel & Crop",
        "name": "French Textured Crop",
        "desc": "Kompakter French Crop mit texturiertem Deckhaar und Low Fade",
        "aliases": ["crop_french_textured", "french_crop", "french_textured", "m5"]
    },

    # -------------------------------------------------------------
    # 03_QUIFF_VOLUME
    # -------------------------------------------------------------
    {
        "id": "quiff_1",
        "blender_object": "quiff_brush_side",
        "category": "quiff",
        "category_label": "Tolle & Pompadour",
        "name": "Brush-Up Comb-Over",
        "desc": "Seitlich hochgebürsteter Comb-Over Quiff",
        "aliases": ["quiff_brush_side", "quiff_side_swept", "quiff_taper_brush", "comb_over_taper", "bd_hair_15", "hair27", "q1"]
    },
    {
        "id": "quiff_2",
        "blender_object": "quiff_modern_high",
        "category": "quiff",
        "category_label": "Tolle & Pompadour",
        "name": "Modern High Pompadour",
        "desc": "Hohe Tolle mit rasierten Seiten (Ronaldo Style)",
        "aliases": ["quiff_modern_high", "quiff_modern", "quiff_high", "quiff_pomp", "bd_hair_06", "hair18", "q2"]
    },
    {
        "id": "quiff_3",
        "blender_object": "quiff_textured_crest",
        "category": "quiff",
        "category_label": "Tolle & Pompadour",
        "name": "Textured Crest",
        "desc": "Mohawk-artiger aufgestellter Crest mit Taper",
        "aliases": ["quiff_textured_crest", "quiff_crest", "mohawk_taper", "bd_hair_02", "hair14", "q3"]
    },
    {
        "id": "quiff_4",
        "blender_object": "hair07",
        "category": "quiff",
        "category_label": "Tolle & Pompadour",
        "name": "Power Quiff",
        "desc": "Klassische Stürmer-Tolle (Füllkrug / Demirovic)",
        "aliases": ["hair07", "hair7", "q4"]
    },
    {
        "id": "quiff_5",
        "blender_object": "quiff_volume_pomp",
        "category": "quiff",
        "category_label": "Tolle & Pompadour",
        "name": "Wide Volume Pomp",
        "desc": "Breite, maximal voluminöse Pompadour-Tolle",
        "aliases": ["quiff_volume_pomp", "pompadour_volume", "bd_hair_16", "hair28", "hair02", "hair2", "hair04", "hair4", "q5"]
    },
    {
        "id": "quiff_6",
        "blender_object": "quiff_sport_taper",
        "category": "quiff",
        "category_label": "Tolle & Pompadour",
        "name": "Sport Taper Quiff",
        "desc": "Sportliche, flach nach hinten auslaufende Tolle mit sauberem Taper Fade",
        "aliases": ["quiff_sport_taper", "sport_taper", "quiff_taper", "q6"]
    },

    # -------------------------------------------------------------
    # 04_CLASSIC_PARTED
    # -------------------------------------------------------------
    {
        "id": "part_1",
        "blender_object": "part_classic_executive",
        "category": "part",
        "category_label": "Scheitel & Glatt",
        "name": "Classic Side Part",
        "desc": "Eleganter scharfer Scheitel (Toni Kroos / Müller)",
        "aliases": ["part_classic_executive", "part_sharp_side", "part_slicked_back", "side_part_classic", "bd_hair_20", "hair32", "p1"]
    },
    {
        "id": "part_2",
        "blender_object": "part_middle_curtains",
        "category": "part",
        "category_label": "Scheitel & Glatt",
        "name": "Middle Curtains 90s",
        "desc": "Mittelscheitel mit längeren Vorhang-Strähnen",
        "aliases": ["part_middle_curtains", "part_middle_curtain", "curtain_bangs", "curtains", "bd_hair_18", "hair30", "p2"]
    },
    {
        "id": "part_3",
        "blender_object": "part_side_flow",
        "category": "part",
        "category_label": "Scheitel & Glatt",
        "name": "Surfer Side Flow",
        "desc": "Schwungvoller Seitenscheitel (Marvin Ducksch)",
        "aliases": ["part_side_flow", "part_wavy_flow", "surfer_flow", "bd_hair_01", "hair13", "hair06", "hair6", "p3"]
    },
    {
        "id": "part_4",
        "blender_object": "hair11",
        "category": "part",
        "category_label": "Scheitel & Glatt",
        "name": "Sleek Side Part",
        "desc": "Klassischer glatter Seitenscheitel (Mitchell Weiser)",
        "aliases": ["hair11", "p4"]
    },

    # -------------------------------------------------------------
    # 05_AFRO_CURLS
    # -------------------------------------------------------------
    {
        "id": "afro_1",
        "blender_object": "afro_ringlets_sphere",
        "category": "afro",
        "category_label": "Afro & Kringel",
        "name": "Ringlets Afro Sphere",
        "desc": "Runder dichter Ringellocken-Afro (Fellaini / Dante)",
        "aliases": ["afro_ringlets_sphere", "afro_natural_sphere", "afro_sphere", "bd_hair_14", "hair26", "hair08", "hair8", "a1"]
    },
    {
        "id": "afro_2",
        "blender_object": "afro_blowout_taper",
        "category": "afro",
        "category_label": "Afro & Kringel",
        "name": "Blowout Afro Taper",
        "desc": "Moderner Blowout Afro mit Taper-Seiten (Sané / Boniface)",
        "aliases": ["afro_blowout_taper", "afro_tight_high", "blowout_afro", "bd_hair_17", "hair29", "a2"]
    },
    {
        "id": "afro_3",
        "blender_object": "hair05",
        "category": "afro",
        "category_label": "Afro & Kringel",
        "name": "Tight Dense Curls",
        "desc": "Dichte kompakte Naturkrause (Eren Dinkçi)",
        "aliases": ["hair05", "hair5", "a3"]
    },

    # -------------------------------------------------------------
    # 06_BRAIDS_DREADS_LONG
    # -------------------------------------------------------------
    {
        "id": "dreads_1",
        "blender_object": "braids_undercut_strands",
        "category": "dreads",
        "category_label": "Dreads & Lang",
        "name": "Undercut Cornrows Braids",
        "desc": "Geflochtene Cornrows / Braids mit rasiertem Undercut",
        "aliases": ["braids_undercut_strands", "braids_cornrows", "braids_strands", "bd_hair_05", "hair17", "d1"]
    },
    {
        "id": "dreads_2",
        "blender_object": "dreads_crop_top",
        "category": "dreads",
        "category_label": "Dreads & Lang",
        "name": "Short Dreads Crop",
        "desc": "Kurze Dreadlocks mit Taper-Drop Fade",
        "aliases": ["dreads_crop_top", "dreads_fade_drop", "dreads_short", "bd_hair_09", "hair21", "d2"]
    },
    {
        "id": "dreads_3",
        "blender_object": "dreads_mullet_flow",
        "category": "dreads",
        "category_label": "Dreads & Lang",
        "name": "Dread Mullet Flow",
        "desc": "Längere Dreads im Mullet-Flow in den Nacken",
        "aliases": ["dreads_mullet_flow", "dreads_mullet", "bd_hair_19", "hair31", "d3"]
    },
    {
        "id": "long_1",
        "blender_object": "long_half_tied_bun",
        "category": "dreads",
        "category_label": "Dreads & Lang",
        "name": "Half-Tied Man Bun",
        "desc": "Lange Haare zum Man-Bun zusammengebunden",
        "aliases": ["long_half_tied_bun", "long_man_bun", "man_bun", "long_tied_half", "bd_hair_12", "hair24", "l1", "d4"]
    },

    # -------------------------------------------------------------
    # BALD / NONE
    # -------------------------------------------------------------
    {
        "id": "bald",
        "blender_object": None,
        "category": "bald",
        "category_label": "Glatze",
        "name": "Glatze / Clean",
        "desc": "Kein 3D-Haarmesh (reine Kopfhauttextur)",
        "aliases": ["bald", "none", "off", "no_hair", "texture_only", "false", "disabled", "0", "clean", "none_mesh"]
    }
]

# Quick lookup mapping from ANY alias/ID/blender_object -> canonical entry
_LOOKUP: Dict[str, Dict[str, Any]] = {}
for entry in HAIR_CATALOG:
    _LOOKUP[entry["id"].lower()] = entry
    if entry["blender_object"]:
        _LOOKUP[entry["blender_object"].lower()] = entry
    for alias in entry["aliases"]:
        _LOOKUP[alias.lower()] = entry


def get_hair_entry(identifier: Optional[str]) -> Optional[Dict[str, Any]]:
    """Resolves any hair alias, short-id, or blender object name to the full catalog entry."""
    if not identifier:
        return _LOOKUP.get("bald")
    norm = str(identifier).strip().lower()
    return _LOOKUP.get(norm)


def resolve_to_blender_object(identifier: Optional[str]) -> Optional[str]:
    """Returns the exact Blender object name (e.g. 'crop_broccoli_fade') or None for bald."""
    entry = get_hair_entry(identifier)
    return entry["blender_object"] if entry else None


def resolve_to_short_id(identifier: Optional[str]) -> str:
    """Returns the clean canonical short ID (e.g. 'mid_1', 'short_1', 'bald')."""
    entry = get_hair_entry(identifier)
    return entry["id"] if entry else "short_1"


def get_all_hair_entries() -> List[Dict[str, Any]]:
    """Returns the complete list of all 26 hairstyles plus bald option."""
    return list(HAIR_CATALOG)
