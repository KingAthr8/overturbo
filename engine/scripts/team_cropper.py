import os
import cv2
import glob
import json
import shutil
import unicodedata
import re
from pathlib import Path
from typing import Optional
from PIL import Image, ImageOps, ImageDraw, ImageFont
import numpy as np
import sys

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if sys.stderr and hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Ensure project root in sys.path
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from engine.blender_core.hair_catalog import resolve_to_short_id

# --- KONFIGURATION ---
LEAGUES_DIR = str(ROOT_DIR / "leagues")
CLUBS_DIR = str(ROOT_DIR / "assets" / "clubs")
BASE_OUTPUT_DIR = str(ROOT_DIR / "assets" / "heads")
PLAYERS_CONFIG_DIR = str(ROOT_DIR / "config" / "players")
CONFIG_CLUBS_DIR = str(ROOT_DIR / "config" / "clubs")

PAD_TOP = 0.6    
PAD_SIDES = 0.4  
PAD_BOTTOM = 0.3 

TARGET_EYE_CENTER = (512.0, 565.0)
TARGET_EYE_DIST = 180.0
TARGET_LEFT_EYE = (422.0, 565.0)
TARGET_RIGHT_EYE = (602.0, 565.0)
TARGET_NOSE = (512.0, 660.0)
TARGET_MOUTH_LEFT = (440.0, 750.0)
TARGET_MOUTH_RIGHT = (584.0, 750.0)
TARGET_MOUTH_CENTER = (512.0, 750.0)
OUTPUT_CANVAS_SIZE = (1024, 1024)

# Veraltete Legacy-IDs, die bei der automatischen Zuordnung auf moderne Archetypen migriert werden
LEGACY_HAIR_IDS = {
    "hair01", "hair02", "hair03", "hair04", "hair05", "hair06", 
    "hair07", "hair08", "hair09", "hair10", "hair11", "hair12", "hair13",
    "hair1", "hair2", "hair3", "hair4", "hair5", "hair6", "hair7", "hair8", "hair9",
    "hair_01", "hair_02", "hair_03", "hair_04", "hair_05", "hair_06", "hair_13", "default"
}

# Reale Körpergrößen in Zentimetern (Referenz-Standard der Engine ist 180 cm)
# Wirkt ausschließlich im FFmpeg Composite Render Prozess (nicht auf das Blender Mesh)!
KNOWN_PLAYER_HEIGHTS = {
    # Werder Bremen
    "alvero": 202,
    "hein": 193,
    "topp": 192,
    "pieper": 192,
    "malatini": 191,
    "stark": 190,
    "fullkrug": 189,
    "itten": 189,
    "dinkci": 188,
    "ducksch": 188,
    "smarkalev": 188,
    "friedl": 187,
    "stage": 187,
    "kolke": 187,
    "zetterer": 187,
    "wojcik": 186,
    "erevbenagie": 186,
    "lynen": 185,
    "musah": 185,
    "schmetgens": 185,
    "quetant": 184,
    "njinmah": 184,
    "schlager": 184,
    "stalmach": 183,
    "grull": 182,
    "covic": 182,
    "deman": 181,
    "agu": 180,
    "reis": 180,
    "soylu": 180,
    "chuki": 178,
    "weiser": 176,
    "mbangula": 171,

    # VfB Stuttgart
    "zagadou": 196,
    "chabot": 195,
    "seimen": 192,
    "bredlow": 191,
    "karazor": 191,
    "vagnoman": 190,
    "pejcinovic": 189,
    "hendriks": 189,
    "al_dakhil": 187,
    "jaquez": 187,
    "jeltsch": 186,
    "demirovic": 185,
    "nartey": 185,
    "leweling": 184,
    "proemel": 184,
    "stiller": 183,
    "stergiou": 181,
    "fuehrich": 181,
    "mittelstaedt": 180,
    "tomas": 180,
    "el_khannouss": 180,
    "undav": 179,
    "assignon": 179,
    "bouanani": 177,

    # Stars / International / Icons
    "haaland": 195,
    "erling_haaland": 195,
    "messi": 170,
    "lionel_messi": 170,
    "neymar": 175,
    "neymar_jr": 175,
    "olise": 184,
    "michael_olise": 184,
    "ochoa": 180,
    "guillermo_ochoa": 180,
    "default_referee": 180,
}

_detector = None

def get_detector():
    global _detector
    if _detector is None:
        try:
            from mtcnn import MTCNN
            print("[SCOUT] Initialisiere Overturbo Scout (MTCNN)...")
            _detector = MTCNN()
        except ImportError:
            raise RuntimeError("Das Paket 'mtcnn' ist nicht installiert. Bitte mit `pip install mtcnn rembg` installieren.")
    return _detector


def clean_player_name(raw_name: str) -> str:
    """
    Normalisiert Spielernamen robust:
    - Umlaute: ä->ae, ö->oe, ü->ue, ß->ss
    - Akzente: é->e, á->a, etc.
    - Trennzeichen / Leerzeichen -> Unterstrich
    """
    name = raw_name.strip().lower()
    name = name.replace("ä", "ae").replace("ö", "oe").replace("ü", "ue").replace("ß", "ss")
    nfkd = unicodedata.normalize('NFKD', name)
    name = "".join([c for c in nfkd if not unicodedata.combining(c)])
    name = re.sub(r'[^a-z0-9_]', '_', name)
    name = re.sub(r'_+', '_', name).strip('_')
    return name


def extract_skin_from_aligned_texture(aligned_rgb: np.ndarray) -> str:
    """
    Extrahiert die natürliche, reflexionsfreie Grundhautfarbe direkt aus dem
    kanonisch ausgerichteten 1024x1024 UV-Kopfbild (Stirnzentrum & Nasenrücken).
    Vermeidet Bartschatten und Trikot-Rotreflexionen vollständig.
    """
    if aligned_rgb is None or aligned_rgb.ndim != 3 or aligned_rgb.shape[2] < 3:
        return "#D8B29C"

    # 1. Stirnzentrum (frei von Bartwuchs und Trikot-Reflexionen)
    fh = aligned_rgb[380:440, 460:560, :3].reshape(-1, 3).astype(float)
    # 2. Nasenrücken
    nb = aligned_rgb[450:495, 490:530, :3].reshape(-1, 3).astype(float)
    combined = np.vstack([fh, nb])

    # Helligkeitsfilter (schließt dunkles Haar < 75 und Glanzlichter > 245 aus)
    br = np.mean(combined, axis=-1)
    valid = combined[(br >= 75) & (br <= 245)]
    if len(valid) < 20:
        valid = combined

    r = valid[:, 0]
    g = valid[:, 1]
    b = valid[:, 2]

    # Menschliche Haut: R > G >= B
    skin_mask = (r > g * 0.95) & (g >= b * 0.80)
    skin_px = valid[skin_mask]
    if len(skin_px) < 10:
        skin_px = valid

    med = np.median(skin_px, axis=0)
    mr, mg, mb = float(med[0]), float(med[1]), float(med[2])

    # Melanin-Kalibrierung: Verhindert unnatürlichen Sonnenbrand/Rotstich (Deckelt R - G)
    if mr - mg > 45.0:
        target_diff = 42.0
        shift = (mr - mg) - target_diff
        mg = min(255.0, mg + shift * 0.75)
        mb = min(255.0, mb + shift * 0.65)

    return f"#{int(round(mr)):02X}{int(round(mg)):02X}{int(round(mb)):02X}"


def extract_skin_color(img_rgb: np.ndarray, face_info: dict) -> str:
    """
    Extrahiert die natürliche Grundhautfarbe aus reflexions- und schattenfreien Zonen
    (Wangeninnenbereich, Nasenrücken, Glabella/untere Stirn) mittels Farbraum-Kalibrierung.
    Filtert Bartschatten, Glanzlichter und Trikot-Rotreflexionen heraus.
    Gibt einen harmonischen Hex-Code (#RRGGBB) zurück.
    """
    x, y, w, h = face_info['box']
    kp = face_info.get('keypoints', {})
    
    img_h, img_w, _ = img_rgb.shape
    sample_patches = []

    if kp:
        lx, ly = kp.get('left_eye', (0, 0))
        rx, ry = kp.get('right_eye', (0, 0))
        nx, ny = kp.get('nose', (0, 0))
        mlx, mly = kp.get('mouth_left', (0, 0))
        mrx, mry = kp.get('mouth_right', (0, 0))

        eye_y = (ly + ry) / 2.0 if (ly > 0 and ry > 0) else (ny - h * 0.25)
        
        # 1. Bartfreie Wangenzone (zwischen Auge und Nase)
        mid_y = int(eye_y * 0.4 + ny * 0.6)
        r_cheek = max(4, int(w * 0.055))

        if lx > 0 and nx > 0:
            cx_l = int(lx * 0.72 + nx * 0.28)
            p_l = img_rgb[max(0, mid_y - r_cheek):min(img_h, mid_y + r_cheek), max(0, cx_l - r_cheek):min(img_w, cx_l + r_cheek)]
            if p_l.size > 0:
                sample_patches.append(p_l.reshape(-1, 3))

        if rx > 0 and nx > 0:
            cx_r = int(rx * 0.72 + nx * 0.28)
            p_r = img_rgb[max(0, mid_y - r_cheek):min(img_h, mid_y + r_cheek), max(0, cx_r - r_cheek):min(img_w, cx_r + r_cheek)]
            if p_r.size > 0:
                sample_patches.append(p_r.reshape(-1, 3))

        # 2. Nasenrücken (reine Haut ohne Haare/Schatten)
        if nx > 0 and eye_y > 0:
            cx_nb = int(nx)
            cy_nb = int(eye_y * 0.5 + ny * 0.5)
            r_nb = max(3, int(w * 0.035))
            p_nb = img_rgb[max(0, cy_nb - r_nb):min(img_h, cy_nb + r_nb), max(0, cx_nb - r_nb):min(img_w, cx_nb + r_nb)]
            if p_nb.size > 0:
                sample_patches.append(p_nb.reshape(-1, 3))

        # 3. Glabella / unterer Stirnbereich zwischen den Brauen (frei von Haaransatz)
        if lx > 0 and rx > 0:
            cx_gl = int((lx + rx) / 2.0)
            cy_gl = int(eye_y - h * 0.04)
            r_gl = max(4, int(w * 0.04))
            p_gl = img_rgb[max(0, cy_gl - r_gl):min(img_h, cy_gl + r_gl), max(0, cx_gl - r_gl):min(img_w, cx_gl + r_gl)]
            if p_gl.size > 0:
                sample_patches.append(p_gl.reshape(-1, 3))

    # Fallback bei fehlenden Landmarks
    if not sample_patches:
        cy1, cy2 = max(0, y + int(h * 0.35)), min(img_h, y + int(h * 0.60))
        cx1, cx2 = max(0, x + int(w * 0.30)), min(img_w, x + int(w * 0.70))
        center_patch = img_rgb[cy1:cy2, cx1:cx2]
        if center_patch.size > 0:
            sample_patches.append(center_patch.reshape(-1, 3))

    if not sample_patches:
        return "#D8B29C"

    all_px = np.vstack(sample_patches)

    r = all_px[:, 0].astype(float)
    g = all_px[:, 1].astype(float)
    b = all_px[:, 2].astype(float)
    brightness = (r + g + b) / 3.0

    # Ausschluss von Glanzlichtern (> 235), tiefen Schatten (< 55)
    # und unnatürlichen Farbtönen (Menschliche Haut: R > G >= B)
    valid_mask = (
        (brightness >= 55) &
        (brightness <= 235) &
        (r > g * 0.95) &
        (g >= b * 0.82)
    )

    valid_px = all_px[valid_mask]
    if len(valid_px) < 12:
        valid_px = all_px

    med = np.median(valid_px, axis=0).astype(int)

    # Sanfte Korrektur bei extremem Studiolicht / Trikot-Rotreflexionen
    # Verhindert, dass helle europäische Haut lehmrot oder graurot wird
    mr, mg, mb = float(med[0]), float(med[1]), float(med[2])
    if mr > mg * 1.45:
        mg = min(255.0, mg * 1.08)
        mb = min(255.0, mb * 1.08)
        med = np.array([mr, mg, mb], dtype=int)

    return f"#{int(med[0]):02X}{int(med[1]):02X}{int(med[2]):02X}"


def extract_hair_color(aligned_rgb: np.ndarray, skin_hex: str = None) -> str:
    """
    Extrahiert die natürliche Grundhaarfarbe aus der oberen Kopfzone (Y: 160-390, X: 340-684).
    Filtert Hautpixel, Glanzlichter und Hintergrund aus und ermittelt die dominante Grundfarbe
    mittels robustem Perzentil-Sampling.
    """
    hair_patch = aligned_rgb[160:390, 340:684]
    if hair_patch.size == 0:
        return "#1A1A1A"

    # Hintergrund-Ausschluss (Weiß/Grau > 238 in allen Kanälen)
    non_bg = (hair_patch[:, :, 0] < 238) | (hair_patch[:, :, 1] < 238) | (hair_patch[:, :, 2] < 238)
    px = hair_patch[non_bg]
    if len(px) == 0:
        return "#1A1A1A"

    r = px[:, 0].astype(float)
    g = px[:, 1].astype(float)
    b = px[:, 2].astype(float)
    brightness = (r + g + b) / 3.0

    skin_r, skin_g, skin_b = 210, 160, 130
    if skin_hex and skin_hex.startswith("#") and len(skin_hex) == 7:
        try:
            skin_r = int(skin_hex[1:3], 16)
            skin_g = int(skin_hex[3:5], 16)
            skin_b = int(skin_hex[5:7], 16)
        except ValueError:
            pass

    skin_dist = np.sqrt((r - skin_r)**2 + (g - skin_g)**2 + (b - skin_b)**2)
    is_skin_or_highlight = (skin_dist < 42.0) | ((r > 165) & (g > 125) & (b > 95) & (r > b + 15) & (brightness > 130)) | (brightness > 230)
    hair_px = px[~is_skin_or_highlight]

    if len(hair_px) < 40:
        hair_px = px[brightness < 215]
        if len(hair_px) == 0:
            hair_px = px

    base_color = np.percentile(hair_px, 35, axis=0).astype(int)
    base_color = np.clip(base_color, 18, 225)
    return f"#{int(base_color[0]):02X}{int(base_color[1]):02X}{int(base_color[2]):02X}"


def predict_hair_archetype(aligned_rgb: np.ndarray, skin_hex: str = None) -> tuple:
    """
    Klassifiziert automatisch den Haartyp aus dem kanonisch ausgerichteten UV-Gesichtsbild (1024x1024).
    Gibt (archetype_name, stats_dict) zurück.
    """
    skin_r, skin_g, skin_b = 210, 160, 130
    if skin_hex and skin_hex.startswith("#") and len(skin_hex) == 7:
        try:
            skin_r = int(skin_hex[1:3], 16)
            skin_g = int(skin_hex[3:5], 16)
            skin_b = int(skin_hex[5:7], 16)
        except ValueError:
            pass

    def get_hair_mask(patch):
        r = patch[:, :, 0].astype(float)
        g = patch[:, :, 1].astype(float)
        b = patch[:, :, 2].astype(float)
        brightness = (r + g + b) / 3.0
        non_bg = (brightness < 235)
        skin_dist = np.sqrt((r - skin_r)**2 + (g - skin_g)**2 + (b - skin_b)**2)
        is_skin = (skin_dist < 42.0) | ((r > 165) & (g > 125) & (b > 95) & (r > b + 15) & (brightness > 130))
        return non_bg & (~is_skin)

    # Paket L2: Kalibrierte UV-Zonen (passend zur 1024x1024 Base-Head UV-SSOT, Augen bei Y~557)
    # 1. Crown / Top-Zone Y: 210-420, X: 320-720
    top_patch = aligned_rgb[210:420, 320:720]
    top_mask = get_hair_mask(top_patch)
    top_ratio = float(np.mean(top_mask))

    # 2. High-Volume / Quiff-Zone Y: 175-290, X: 360-680
    high_patch = aligned_rgb[175:290, 360:680]
    high_mask = get_hair_mask(high_patch)
    high_ratio = float(np.mean(high_mask))

    # 3. Side-Zones Y: 320-510 (Links: 240-360, Rechts: 680-800)
    side_l_mask = get_hair_mask(aligned_rgb[320:510, 240:360])
    side_r_mask = get_hair_mask(aligned_rgb[320:510, 680:800])
    side_ratio = float((np.mean(side_l_mask) + np.mean(side_r_mask)) / 2.0)

    # 3b. Links/Rechts-Asymmetrie der Krone (erkennt Seitenscheitel & Comb-Over Quiff!)
    crown_asym = abs(float(np.mean(top_mask[:, :200])) - float(np.mean(top_mask[:, 200:])))

    # 4. Textur & Locken via Laplacian auf erodierter Haarmaske (kalibriert fuer 1024px Studio-Portraets: 20..250)
    gray_top = cv2.cvtColor(top_patch, cv2.COLOR_RGB2GRAY)
    kernel = np.ones((5, 5), np.uint8)
    eroded_mask = cv2.erode(top_mask.astype(np.uint8), kernel)
    lap = cv2.Laplacian(gray_top, cv2.CV_64F)
    if np.sum(eroded_mask) > 80:
        masked_lap_var = float(np.var(lap[eroded_mask > 0]))
    else:
        masked_lap_var = 0.0

    # 5. Oberste Haargrenze (TopY)
    col_hair = get_hair_mask(aligned_rgb[100:460, 340:700])
    hair_rows = np.where(np.sum(col_hair, axis=1) > 25)[0]
    top_y = int(100 + hair_rows[0]) if len(hair_rows) > 0 else 460

    # Kalibrierte regelbasierte Zuordnung (verhindert Katalog-Kollaps auf 2 IDs!)
    if top_ratio < 0.14 and top_y > 365:
        archetype = "bald"
    elif top_ratio < 0.44 or (high_ratio < 0.03 and top_y > 282):
        # Gruppe 1: 01_SHORT_FADE (Buzz / Box / Caesar)
        if top_ratio < 0.34 and side_ratio < 0.16:
            archetype = "fade_buzzcut_clean"
        elif masked_lap_var >= 75.0:
            archetype = "fade_box_crop"
        elif side_ratio >= 0.30:
            archetype = "fade_crew_caesar"
        else:
            archetype = "fade_buzzcut_clean"
    elif high_ratio >= 0.28 and side_ratio >= 0.80:
        # Gruppe 5 / 4: Sehr viel Volumen an Krone & Seiten (Afro / Flow)
        if crown_asym >= 0.045:
            archetype = "part_side_flow"
        elif masked_lap_var >= 110.0:
            archetype = "afro_ringlets_sphere"
        else:
            archetype = "afro_blowout_taper"
    elif crown_asym >= 0.04 and high_ratio >= 0.12:
        # Asymmetrischer Scheitel oder Brush-Side Quiff (z.B. Fuehrich, Weiser)
        if side_ratio >= 0.62:
            archetype = "part_classic_executive" if masked_lap_var >= 100.0 else "part_side_flow"
        else:
            archetype = "quiff_brush_side"
    elif high_ratio >= 0.20 or top_y <= 258:
        # Gruppe 3: Tolle / Sport Taper / Pompadour
        if side_ratio < 0.42:
            archetype = "quiff_modern_high"
        elif masked_lap_var >= 95.0:
            archetype = "quiff_textured_crest"
        else:
            archetype = "quiff_sport_taper"
    elif masked_lap_var >= 115.0:
        # Gruppe 2: Strukturierter Crop / Broccoli / Spikes
        if side_ratio >= 0.55:
            archetype = "crop_broccoli_fade"
        else:
            archetype = "crop_messy_texture"
    elif side_ratio >= 0.58:
        # Gruppe 4: Scheitel / Forward Mop
        archetype = "part_side_flow" if crown_asym >= 0.025 else "crop_forward_mop"
    else:
        # Kompakter moderner French Crop (mittlere Laenge, saubere Seiten)
        archetype = "crop_french_textured"

    archetype_short = resolve_to_short_id(archetype)
    stats = {
        "archetype": archetype_short,
        "raw_archetype": archetype,
        "top_ratio": round(top_ratio, 3),
        "high_ratio": round(high_ratio, 3),
        "side_ratio": round(side_ratio, 3),
        "crown_asym": round(crown_asym, 3),
        "lap_var": round(masked_lap_var, 1),
        "top_y": top_y
    }
    return archetype_short, stats


def update_or_create_player_config(
    player_name: str,
    club_name: str,
    skin_hex: str,
    hair_type: str,
    hair_hex: str = "#1A1A1A",
    force_hair: bool = False,
    preserve_existing_colors: bool = False,
    preserve_hair: bool = False,
    custom_height_cm: int = None,
    custom_number: int = None,
    custom_role: str = None,
    custom_preferred_foot: str = None,
    league_name: str = "bundesliga",
) -> tuple:
    """
    Erstellt oder aktualisiert die JSON-Config für den Spieler in:
    1. leagues/{league_name}/{club_name}/configs/players/{player_name}.json (neue Liga-Struktur)
    2. config/players/{club_name}/{player_name}.json (Legacy & Engine Sync)
    Migriert alte Platzhalter-IDs (z.B. hair13) automatisch auf den neuen semantischen Archetyp
    und trägt die reale Spielergröße (height_cm) ein.
    Gibt (final_hair_type, final_height_cm) zurück.
    """
    club_subdir = club_name.strip() if club_name else ""
    legacy_target_dir = os.path.join(PLAYERS_CONFIG_DIR, club_subdir) if club_subdir else PLAYERS_CONFIG_DIR
    os.makedirs(legacy_target_dir, exist_ok=True)
    legacy_cfg_file = os.path.join(legacy_target_dir, f"{player_name}.json")

    leagues_target_dir = os.path.join(LEAGUES_DIR, league_name, club_subdir, "configs", "players") if club_subdir else os.path.join(LEAGUES_DIR, league_name, "configs", "players")
    leagues_cfg_file = os.path.join(leagues_target_dir, f"{player_name}.json")
    root_fallback_file = os.path.join(PLAYERS_CONFIG_DIR, f"{player_name}.json")
    
    existing_cfg = {}
    load_source = None
    if os.path.exists(leagues_cfg_file):
        load_source = leagues_cfg_file
    elif os.path.exists(legacy_cfg_file):
        load_source = legacy_cfg_file
    elif os.path.exists(root_fallback_file):
        load_source = root_fallback_file

    if load_source:
        try:
            with open(load_source, "r", encoding="utf-8") as f:
                existing_cfg = json.load(f)
        except Exception as e:
            print(f"[WARN] Konnte bestehende Config fuer {player_name} nicht lesen: {e}")

    face_rel_path = f"assets/heads/{club_name}/{player_name}.png" if club_name else f"assets/heads/{player_name}.png"

    # Haartyp bestimmen: Falls bereits manuell gesetzt (oder --preserve-hair), beibehalten
    existing_hair = existing_cfg.get("hair", {})
    current_type = existing_hair.get("type", "").strip().lower()
    
    if preserve_hair and current_type:
        final_hair_type = resolve_to_short_id(existing_hair.get("type"))
    elif force_hair or not current_type or current_type in LEGACY_HAIR_IDS:
        final_hair_type = resolve_to_short_id(hair_type)
    else:
        final_hair_type = resolve_to_short_id(existing_hair.get("type"))

    # Spielergröße (height_cm) ermitteln
    final_height_cm = existing_cfg.get("height_cm")
    if final_height_cm is None or final_height_cm <= 0:
        if custom_height_cm is not None and custom_height_cm > 0:
            final_height_cm = custom_height_cm
        else:
            role_str = str(custom_role or existing_cfg.get("role", "outfield")).lower()
            is_gk = "gk" in role_str or "keeper" in role_str or "goalkeeper" in role_str or player_name in ("kolke", "zetterer", "hein", "schlager", "smarkalev", "bredlow", "seimen")
            final_height_cm = KNOWN_PLAYER_HEIGHTS.get(player_name, 188 if is_gk else 182)

    # Rolle & Nummer bestimmen
    determined_role = existing_cfg.get("role")
    if not determined_role or determined_role == "outfield" and custom_role == "gk":
        determined_role = custom_role or "outfield"

    determined_number = existing_cfg.get("number", 0)
    if (determined_number is None or determined_number == 0) and custom_number:
        determined_number = custom_number

    is_gk = "gk" in str(determined_role).lower()

    # Starker Fuß (preferred_foot / strong_foot)
    determined_foot = existing_cfg.get("preferred_foot") or existing_cfg.get("strong_foot")
    if custom_preferred_foot:
        determined_foot = custom_preferred_foot
    elif not determined_foot:
        determined_foot = "right"

    # Körpertyp (Statur in Blender: standard, slim, muscular, stocky)
    existing_body_type = existing_cfg.get("body_type") or existing_cfg.get("body_shape")
    if existing_body_type:
        determined_body_type = str(existing_body_type).strip().lower()
        if determined_body_type == "athletic":
            determined_body_type = "standard"
    else:
        pos_str = str(existing_cfg.get("position", "")).lower()
        if any(k in pos_str for k in ["flügel", "winger", "linksaußen", "rechtsaußen"]):
            determined_body_type = "slim"
        elif any(k in pos_str for k in ["innenverteidiger", "abwehr", "iv", "defensives mittelfeld"]):
            determined_body_type = "muscular"
        elif any(k in pos_str for k in ["mittelstürmer", "stürmer", "center forward", "torjäger", "brecher"]):
            determined_body_type = "stocky"
        else:
            determined_body_type = "standard"

    # Bestehende manuelle Farben im [SKIP-FAST]-Pfad (preserve_existing_colors=True) schuetzen!
    existing_skin_hex = (
        existing_cfg.get("skin", {}).get("tint_hex")
        if isinstance(existing_cfg.get("skin"), dict)
        else None
    )
    existing_hair_hex = (
        existing_cfg.get("hair", {}).get("tint_hex")
        if isinstance(existing_cfg.get("hair"), dict)
        else None
    )
    eff_skin_hex = existing_skin_hex if (preserve_existing_colors and existing_skin_hex) else skin_hex
    keep_hair_hex = (preserve_existing_colors or preserve_hair) and bool(existing_hair_hex)
    eff_hair_hex = existing_hair_hex if keep_hair_hex else hair_hex

    # Saubere Standard-Struktur (SSOT)
    new_cfg = {
        "player_id": existing_cfg.get("player_id", player_name),
        "player_ident": existing_cfg.get("player_ident", player_name),
        "role": determined_role,
        "club_id": club_name or existing_cfg.get("club_id", ""),
        "kit_id": existing_cfg.get("kit_id", "home"),
        "number": int(determined_number or 0),
        "height_cm": int(final_height_cm),
        "body_type": determined_body_type,
        "preferred_foot": determined_foot,
        "strong_foot": determined_foot,
        "face_texture": face_rel_path,
        "skin": {
            "tint_hex": eff_skin_hex
        },
        "hair": {
            "type": final_hair_type,
            "tint_hex": eff_hair_hex
        },
        "gloves": existing_cfg.get("gloves", {
            "tint_hex": "#000000" if is_gk else eff_skin_hex
        }),
        "hands": existing_cfg.get("hands", {
            "tint_hex": "#000000" if is_gk else eff_skin_hex
        }),
        "shoes": existing_cfg.get("shoes", {
            "tint_hex": "#000000"
        })
    }

    # Zusätzliche benutzerdefinierte Felder (z.B. render_id, scale, etc.) beibehalten
    for k, v in existing_cfg.items():
        if k not in new_cfg:
            new_cfg[k] = v

    if "skin" in existing_cfg and isinstance(existing_cfg["skin"], dict):
        if not (preserve_existing_colors and existing_skin_hex):
            new_cfg["skin"]["tint_hex"] = eff_skin_hex
    if "gloves" in existing_cfg and isinstance(existing_cfg["gloves"], dict):
        if not (preserve_existing_colors and existing_cfg["gloves"].get("tint_hex")):
            new_cfg["gloves"]["tint_hex"] = "#000000" if is_gk else eff_skin_hex
    if "hands" in existing_cfg and isinstance(existing_cfg["hands"], dict):
        if not (preserve_existing_colors and existing_cfg["hands"].get("tint_hex")):
            new_cfg["hands"]["tint_hex"] = "#000000" if is_gk else eff_skin_hex
    if "hair" in existing_cfg and isinstance(existing_cfg["hair"], dict):
        new_cfg["hair"]["type"] = final_hair_type
        if not keep_hair_hex:
            new_cfg["hair"]["tint_hex"] = eff_hair_hex

    # 1. Speichern in leagues/<league>/<club>/configs/players/ (neue Primär-Struktur)
    if os.path.isdir(os.path.join(LEAGUES_DIR, league_name, club_subdir)):
        os.makedirs(leagues_target_dir, exist_ok=True)
        leagues_cfg = dict(new_cfg)
        leagues_cfg["face_texture"] = f"leagues/{league_name}/{club_name}/assets/heads/{player_name}.png"
        with open(leagues_cfg_file, "w", encoding="utf-8") as f:
            json.dump(leagues_cfg, f, indent=2, ensure_ascii=False)

    # 2. Speichern in config/players/<club>/ (Legacy & Engine-Kompatibilität)
    with open(legacy_cfg_file, "w", encoding="utf-8") as f:
        json.dump(new_cfg, f, indent=2, ensure_ascii=False)

    display_rel = os.path.relpath(leagues_cfg_file, LEAGUES_DIR) if os.path.exists(leagues_cfg_file) else os.path.relpath(legacy_cfg_file, PLAYERS_CONFIG_DIR)
    print(f"   [CONFIG] Player Config: {display_rel} (Size: {final_height_cm}cm, Hair: {final_hair_type} {hair_hex})")
    return final_hair_type, int(final_height_cm)


def _compute_weighted_similarity_matrix(src_pts: np.ndarray, dst_pts: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """
    Berechnet die optimale gewichtete 2D-Ähnlichkeitstransformation (Umeyama / Procrustes):
    s * R * x + t (Isotrope Skalierung, Rotation, Translation ohne anomale Scherkräfte).
    """
    w_norm = weights / np.sum(weights)
    src_c = np.sum(src_pts * w_norm[:, None], axis=0)
    dst_c = np.sum(dst_pts * w_norm[:, None], axis=0)

    src_d = src_pts - src_c
    dst_d = dst_pts - dst_c

    H = np.zeros((2, 2))
    for i in range(len(weights)):
        H += w_norm[i] * np.outer(src_d[i], dst_d[i])

    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[1, :] *= -1
        R = Vt.T @ U.T

    var_src = np.sum(w_norm * np.sum(src_d**2, axis=1))
    scale = (S[0] + S[1]) / max(1e-6, var_src)

    T = dst_c - scale * (R @ src_c)
    M = np.zeros((2, 3), dtype=np.float32)
    M[:2, :2] = scale * R
    M[:2, 2] = T
    return M


def align_face_to_uv(
    img_rgb: np.ndarray,
    face_info: dict,
    target_left_eye=TARGET_LEFT_EYE,
    target_right_eye=TARGET_RIGHT_EYE,
    target_nose=TARGET_NOSE,
    target_mouth_left=TARGET_MOUTH_LEFT,
    target_mouth_right=TARGET_MOUTH_RIGHT,
    target_mouth_center=TARGET_MOUTH_CENTER,
    target_eye_center=TARGET_EYE_CENTER,
    target_eye_dist=TARGET_EYE_DIST,
    output_size=OUTPUT_CANVAS_SIZE
) -> np.ndarray:
    """
    Richtet das Gesicht mittels gewichteter 5-Punkt Ähnlichkeitstransformation (Procrustes / Umeyama)
    exakt an den kanonischen Blender UV-Map Landmark-Koordinaten aus.
    Verankert primär die starre Schädelgeometrie (Augen und Nasenspitze auf Y=660),
    sodass mimische Mundverzerrungen (Lachen, variierende Mundhöhe) die 3D-Nase nicht verschieben.
    Fällt bei verdeckten Landmarks nahtlos auf 3-Punkt oder 2-Punkt zurück.
    """
    kp = face_info.get('keypoints', {})
    lx, ly = float(kp.get('left_eye', (0, 0))[0]), float(kp.get('left_eye', (0, 0))[1])
    rx, ry = float(kp.get('right_eye', (0, 0))[0]), float(kp.get('right_eye', (0, 0))[1])
    nx, ny = float(kp.get('nose', (0, 0))[0]), float(kp.get('nose', (0, 0))[1])
    mlx, mly = float(kp.get('mouth_left', (0, 0))[0]), float(kp.get('mouth_left', (0, 0))[1])
    mrx, mry = float(kp.get('mouth_right', (0, 0))[0]), float(kp.get('mouth_right', (0, 0))[1])

    has_eyes = (lx > 0 and rx > 0)
    has_nose = (nx > 0 and ny > max(ly, ry))
    has_mouth = (mlx > 0 and mrx > 0 and min(mly, mry) > ny)

    if has_eyes and has_nose and has_mouth:
        # Volle 5-Punkt gewichtete Transformation (Nase & Augen stark verankert)
        src_5 = np.float32([[lx, ly], [rx, ry], [nx, ny], [mlx, mly], [mrx, mry]])
        dst_5 = np.float32([
            [target_left_eye[0], target_left_eye[1]],
            [target_right_eye[0], target_right_eye[1]],
            [target_nose[0], target_nose[1]],
            [target_mouth_left[0], target_mouth_left[1]],
            [target_mouth_right[0], target_mouth_right[1]],
        ])
        weights = np.array([1.2, 1.2, 2.5, 0.4, 0.4], dtype=np.float32)
        M = _compute_weighted_similarity_matrix(src_5, dst_5, weights)
    elif has_eyes and has_nose:
        # 3-Punkt Cranial Anker (Augen + Nase)
        src_3 = np.float32([[lx, ly], [rx, ry], [nx, ny]])
        dst_3 = np.float32([
            [target_left_eye[0], target_left_eye[1]],
            [target_right_eye[0], target_right_eye[1]],
            [target_nose[0], target_nose[1]],
        ])
        weights = np.array([1.0, 1.0, 2.0], dtype=np.float32)
        M = _compute_weighted_similarity_matrix(src_3, dst_3, weights)
    elif has_eyes and has_mouth:
        # Fallback 3-Punkt Augen + Mund-Zentrum
        mx, my = (mlx + mrx) / 2.0, (mly + mry) / 2.0
        src_pts = np.float32([[lx, ly], [rx, ry], [mx, my]])
        dst_pts = np.float32([
            [target_left_eye[0], target_left_eye[1]],
            [target_right_eye[0], target_right_eye[1]],
            [target_mouth_center[0], target_mouth_center[1]]
        ])
        M = cv2.getAffineTransform(src_pts, dst_pts)
    elif has_eyes:
        # Fallback 2-Punkt Augenrotation + Skalierung
        cur_eye_center = ((lx + rx) / 2.0, (ly + ry) / 2.0)
        cur_eye_dist = np.linalg.norm(np.array([rx, ry]) - np.array([lx, ly]))
        target_dist = float(np.linalg.norm(np.array(target_right_eye) - np.array(target_left_eye)))
        scale = target_dist / max(10.0, float(cur_eye_dist))

        dY = ry - ly
        dX = rx - lx
        angle = float(np.degrees(np.arctan2(dY, dX)))

        target_center = (
            (target_left_eye[0] + target_right_eye[0]) / 2.0,
            (target_left_eye[1] + target_right_eye[1]) / 2.0
        )

        M = cv2.getRotationMatrix2D(cur_eye_center, angle, scale)
        M[0, 2] += (target_center[0] - cur_eye_center[0])
        M[1, 2] += (target_center[1] - cur_eye_center[1])
    else:
        # Identity Fallback
        M = np.float32([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

    aligned_rgb = cv2.warpAffine(
        img_rgb, M, output_size,
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255)
    )
    return aligned_rgb


def generate_squad_overview(output_dir: str, club_name: str, squad_items: list, league_name: str = "bundesliga") -> str:
    """
    Erstellt ein professionelles Squad-Overview Kontaktraster (_squad_overview.png)
    mit Gesicht-Thumbnail, Name, Größe (height_cm), Frisur, Haut- und Haarfarbfeld.
    Synchronisiert automatisch zwischen leagues/<league>/<club>/assets/heads/ und assets/heads/<club>/.
    """
    if not squad_items:
        return None

    squad_items = sorted(squad_items, key=lambda x: x["name"])

    cols = 6
    num_players = len(squad_items)
    rows = (num_players + cols - 1) // cols

    cell_w = 260
    cell_h = 320
    thumb_size = 180
    margin = 30
    header_h = 90

    total_w = margin * 2 + cols * cell_w
    total_h = margin * 2 + header_h + rows * cell_h

    canvas = Image.new("RGBA", (total_w, total_h), (22, 24, 28, 255))
    draw = ImageDraw.Draw(canvas)

    from config.path_resolver import load_ui_font

    font_title = load_ui_font(36, project_root=ROOT_DIR)
    font_name = load_ui_font(16, project_root=ROOT_DIR)
    font_meta = load_ui_font(13, project_root=ROOT_DIR)
    font_code = load_ui_font(12, project_root=ROOT_DIR)

    club_title = club_name.replace("_", " ").upper()
    draw.text((margin, margin), f"OVERTURBO SQUAD SCOUT -- {club_title}", fill=(240, 240, 240, 255), font=font_title)
    draw.text((margin, margin + 46), f"Automatisierte Gesichts-, Haut- und Frisuren-Pipeline ({num_players} Spieler)", fill=(160, 165, 175, 255), font=font_meta)
    draw.line([(margin, margin + 75), (total_w - margin, margin + 75)], fill=(50, 55, 65, 255), width=2)

    for idx, p in enumerate(squad_items):
        r = idx // cols
        c = idx % cols
        x0 = margin + c * cell_w
        y0 = margin + header_h + r * cell_h

        card_rect = [x0 + 4, y0 + 4, x0 + cell_w - 8, y0 + cell_h - 8]
        draw.rounded_rectangle(card_rect, radius=8, fill=(30, 33, 38, 255), outline=(48, 52, 60, 255), width=1)

        head_path = p.get("head_path")
        if head_path and os.path.exists(head_path):
            try:
                head_img = Image.open(head_path).convert("RGBA")
                head_img = head_img.resize((thumb_size, thumb_size), Image.Resampling.LANCZOS)
                thumb_x = x0 + (cell_w - thumb_size) // 2
                thumb_y = y0 + 12
                canvas.paste(head_img, (thumb_x, thumb_y), head_img)
            except Exception:
                pass

        info_y = y0 + thumb_size + 18
        name_str = p.get("name", "Unknown").upper()
        draw.text((x0 + 16, info_y), name_str, fill=(255, 255, 255, 255), font=font_name)

        height_cm = p.get("height_cm", 182)
        hair_type = p.get("hair_type", "default")
        hair_clean = hair_type.replace("_", " ")
        draw.text((x0 + 16, info_y + 22), f"{height_cm} cm | {hair_clean}", fill=(110, 200, 255, 255), font=font_meta)

        skin_hex = p.get("skin_hex", "#D8B29C")
        hair_hex = p.get("hair_hex", "#1A1A1A")
        swatch_y = info_y + 44
        swatch_size = 14
        
        try:
            draw.rectangle([x0 + 16, swatch_y, x0 + 16 + swatch_size, swatch_y + swatch_size], fill=skin_hex, outline=(120, 120, 120, 255))
        except Exception:
            pass
        draw.text((x0 + 16 + swatch_size + 6, swatch_y - 1), f"Skin {skin_hex}", fill=(180, 180, 180, 255), font=font_code)

        h_swatch_x = x0 + 130
        try:
            draw.rectangle([h_swatch_x, swatch_y, h_swatch_x + swatch_size, swatch_y + swatch_size], fill=hair_hex, outline=(120, 120, 120, 255))
        except Exception:
            pass
        draw.text((h_swatch_x + swatch_size + 6, swatch_y - 1), f"Hair {hair_hex}", fill=(180, 180, 180, 255), font=font_code)

    overview_path = os.path.join(output_dir, "_squad_overview.png")
    canvas.save(overview_path, "PNG")
    print(f"   [OVERVIEW] Squad-Kontaktraster erfolgreich erstellt: {overview_path}")

    # Dual-Sync / Mirroring
    try:
        if "leagues" in output_dir:
            if club_name:
                legacy_dir = os.path.join(BASE_OUTPUT_DIR, club_name)
                os.makedirs(legacy_dir, exist_ok=True)
                canvas.save(os.path.join(legacy_dir, "_squad_overview.png"), "PNG")
        else:
            if club_name:
                leagues_head_dir = os.path.join(LEAGUES_DIR, league_name, club_name, "assets", "heads")
                if os.path.isdir(os.path.join(LEAGUES_DIR, league_name, club_name)):
                    os.makedirs(leagues_head_dir, exist_ok=True)
                    canvas.save(os.path.join(leagues_head_dir, "_squad_overview.png"), "PNG")
    except Exception as e:
        print(f"   [WARN] Kontaktraster-Mirroring fehlgeschlagen: {e}")

    return overview_path


def process_portrait(
    img_path: str,
    output_dir: str,
    player_name: str,
    club_name: str = "",
    league_name: str = "bundesliga",
    force: bool = False,
    align_mode: str = "elastic",
    preserve_hair: bool = False,
    custom_height_cm: int = None,
    custom_number: int = None,
    custom_role: str = None,
    custom_preferred_foot: str = None,
) -> dict:
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"{player_name}.png")

    mirror_paths = []
    if "leagues" in output_dir:
        if club_name:
            legacy_dir = os.path.join(BASE_OUTPUT_DIR, club_name)
            os.makedirs(legacy_dir, exist_ok=True)
            mirror_paths.append(os.path.join(legacy_dir, f"{player_name}.png"))
    else:
        if club_name:
            leagues_head_dir = os.path.join(LEAGUES_DIR, league_name, club_name, "assets", "heads")
            if os.path.isdir(os.path.join(LEAGUES_DIR, league_name, club_name)):
                os.makedirs(leagues_head_dir, exist_ok=True)
                mirror_paths.append(os.path.join(leagues_head_dir, f"{player_name}.png"))
    
    # Smart Fast-Path: Wenn die Textur bereits existiert und nicht erzwungen wird,
    # analysieren wir direkt die fertige Textur (extrem schnell, kein MTCNN/Rembg noetig!)
    if os.path.exists(out_path) and not force:
        try:
            existing_img = Image.open(out_path).convert("RGB")
            aligned_rgb = np.array(existing_img)
            
            # Priorisiere neue Ligastruktur beim Einlesen bestehender Configs
            cfg_path = os.path.join(LEAGUES_DIR, league_name, club_name, "configs", "players", f"{player_name}.json")
            if not os.path.exists(cfg_path):
                cfg_path = os.path.join(PLAYERS_CONFIG_DIR, club_name, f"{player_name}.json")
            
            # Hautfarbe & Haarfarbe: bestehende manuelle Werte aus der Config im [SKIP-FAST]-Pfad bewahren!
            skin_hex = extract_skin_from_aligned_texture(aligned_rgb)
            hair_hex = extract_hair_color(aligned_rgb, skin_hex=skin_hex)
            if os.path.exists(cfg_path):
                with open(cfg_path, "r", encoding="utf-8") as f:
                    cfg_data = json.load(f)
                    if isinstance(cfg_data.get("skin"), dict) and cfg_data["skin"].get("tint_hex"):
                        skin_hex = cfg_data["skin"]["tint_hex"]
                    if isinstance(cfg_data.get("hair"), dict) and cfg_data["hair"].get("tint_hex"):
                        hair_hex = cfg_data["hair"]["tint_hex"]

            predicted_hair, stats = predict_hair_archetype(aligned_rgb, skin_hex=skin_hex)
            
            # Config aktualisieren (migriert Legacy-IDs & synchronisiert Größe, bewahrt manuelle Farben!)
            final_hair, final_height = update_or_create_player_config(
                player_name,
                club_name,
                skin_hex,
                predicted_hair,
                hair_hex=hair_hex,
                preserve_existing_colors=True,
                custom_height_cm=custom_height_cm,
                custom_number=custom_number,
                custom_role=custom_role,
                custom_preferred_foot=custom_preferred_foot,
                league_name=league_name,
            )

            # Spiegeln, falls am alternativen Pfad noch nicht vorhanden
            for mp in mirror_paths:
                if not os.path.exists(mp):
                    shutil.copy2(out_path, mp)
            
            print(f"   [SKIP-FAST] Textur existiert bereits: {player_name}.png ({final_height}cm, Hair: {final_hair})")
            return {
                "name": player_name,
                "head_path": out_path,
                "height_cm": final_height,
                "skin_hex": skin_hex,
                "hair_type": final_hair,
                "hair_hex": hair_hex
            }
        except Exception as e:
            print(f"   [WARN] Schnellanalyse fuer {player_name} fehlgeschlagen ({e}), starte Volldetektion...")

    # EXIF-orientierungsfestes Laden mit Pillow
    try:
        pil_raw = Image.open(img_path)
        pil_raw = ImageOps.exif_transpose(pil_raw).convert("RGB")
        img_rgb = np.array(pil_raw)
    except Exception as e:
        print(f"[ERROR] Konnte Bilddatei nicht laden ({img_path}): {e}")
        return None
        
    eff_align_mode = str(align_mode or "elastic").strip().lower()
    if eff_align_mode not in ("elastic", "rigid"):
        eff_align_mode = "elastic"

    main_face = None
    if eff_align_mode == "elastic":
        from engine.blender_core.face_uv_warper import align_face_elastic_to_uv

        print(f"   [ALIGN-ELASTIC] 2-Stufen-TPS-Ausrichtung auf Blender Base-Head UV-SSOT...")
        aligned_rgb, warp_diag = align_face_elastic_to_uv(img_rgb)
        if warp_diag.get("detector") == "none":
            # Sauberer Fallback auf MTCNN-5-Punkt, falls MediaPipe kein Gesicht erkennt
            detector = get_detector()
            faces = detector.detect_faces(img_rgb)
            if not faces:
                print(f"[WARN] Kein Gesicht gefunden bei: {player_name}")
                return None
            main_face = max(faces, key=lambda f: f['box'][2] * f['box'][3])
            aligned_rgb, warp_diag = align_face_elastic_to_uv(img_rgb, mtcnn_face_info=main_face)
        print(
            f"   [ALIGN-ELASTIC] OK ({warp_diag.get('detector')}, "
            f"anchors={warp_diag.get('active_anchors', 0)}, "
            f"max_disp={warp_diag.get('max_input_displacement_px', 0)}px, "
            f"res={warp_diag.get('max_anchor_residual_px', 0)}px, "
            f"{warp_diag.get('total_elapsed_ms', 0)}ms)"
        )
    else:
        detector = get_detector()
        faces = detector.detect_faces(img_rgb)
        if not faces:
            print(f"[WARN] Kein Gesicht gefunden bei: {player_name}")
            return None
        main_face = max(faces, key=lambda f: f['box'][2] * f['box'][3])
        skin_hex_raw = extract_skin_color(img_rgb, main_face)
        print(f"   [SKIN] Erkannte Hautfarbe fuer {player_name}: {skin_hex_raw}")
        print(f"   [ALIGN-RIGID] Richte Gesichts-Landmarks starr (Legacy 5-Punkt) auf UV-Map aus...")
        aligned_rgb = align_face_to_uv(img_rgb, main_face)

    # 2b. Hautfarbe direkt aus UV-ausgerichteter Kopftextur verfeinern (Stirn/Nase ohne Bart & Trikot)
    skin_hex = extract_skin_from_aligned_texture(aligned_rgb)
    print(f"   [SKIN-UV] Kalibrierte Hautfarbe fuer {player_name}: {skin_hex}")
    
    # 3. Frisuren-Archetyp automatisch prognostizieren
    predicted_hair, stats = predict_hair_archetype(aligned_rgb, skin_hex=skin_hex)
    print(f"   [ARCHETYPE] Prognostizierter Haartyp fuer {player_name}: {predicted_hair} (LapVar: {stats['lap_var']}, TopY: {stats['top_y']})")

    # 4. Haarfarbe aus ausgerichteter Kopfzone erkennen
    hair_hex = extract_hair_color(aligned_rgb, skin_hex=skin_hex)
    print(f"   [HAIR] Erkannte Haarfarbe fuer {player_name}: {hair_hex}")
    
    crop_pil = Image.fromarray(aligned_rgb)
    
    # 5. Hintergrund freistellen mit rembg (falls Modell lokal vorhanden)
    u2net_path = os.path.expanduser("~/.u2net/u2net.onnx")
    if os.path.exists(u2net_path):
        try:
            from rembg import remove
            print(f"   [REMBG] Entferne Hintergrund fuer {player_name}...")
            crop_nobg = remove(crop_pil)
        except Exception as e:
            print(f"   [WARN] rembg fehlgeschlagen ({e}), verwende bestehende/ausgerichtete Textur.")
            crop_nobg = crop_pil
    else:
        if os.path.exists(out_path):
            try:
                prev_img = Image.open(out_path)
                if prev_img.mode == "RGBA":
                    crop_nobg = crop_pil.convert("RGBA")
                    if prev_img.size == crop_nobg.size:
                        crop_nobg.putalpha(prev_img.split()[3])
                else:
                    crop_nobg = crop_pil
            except Exception:
                crop_nobg = crop_pil
        else:
            crop_nobg = crop_pil
    
    # 6. Skin-Bleed Canvas & RGBA Alpha-Preservation (Eliminiert weisse Raender)
    def _hex_to_rgb(h: str) -> tuple:
        h = str(h).lstrip('#')
        if len(h) == 6:
            try:
                return tuple(int(h[i:i+2], 16) for i in (0, 2, 4))
            except ValueError:
                pass
        return (216, 178, 156)

    skin_rgb = _hex_to_rgb(skin_hex)

    if crop_nobg.mode == "RGBA" or len(crop_nobg.split()) == 4:
        alpha_arr = np.array(crop_nobg.split()[3])

        # Weicher Alpha-Übergang an den Kanten (eliminiert harte 1-Pixel Treppeneffekte)
        blurred_alpha = cv2.GaussianBlur(alpha_arr, (9, 9), 2.5)
        final_alpha = np.maximum(alpha_arr, (blurred_alpha * 0.85).astype(np.uint8))

        # Sanfter Nacken-Fade (Y=860..1024) + anatomisches Oval-Feathering (bei elastic-Mode)
        neck_fade = np.ones(alpha_arr.shape, dtype=np.float32)
        for y_row in range(860, min(1024, alpha_arr.shape[0])):
            neck_fade[y_row, :] = max(0.0, 1.0 - (y_row - 860) / float(1024 - 860))
        if eff_align_mode == "elastic":
            try:
                from engine.blender_core.face_uv_warper import build_anatomical_face_alpha_mask
                oval_alpha = build_anatomical_face_alpha_mask(canvas_size=(alpha_arr.shape[1], alpha_arr.shape[0]))
                neck_fade = neck_fade * oval_alpha
            except Exception:
                pass
        final_alpha = (final_alpha.astype(np.float32) * neck_fade).astype(np.uint8)

        # Skin-Bleed Canvas: Hintergrund mit skin_rgb füllen, damit transparente Kanten perfekt überblenden
        skin_canvas = Image.new("RGB", crop_nobg.size, skin_rgb)
        skin_canvas.paste(crop_nobg, mask=Image.fromarray(alpha_arr))
        final_head = skin_canvas.convert("RGBA")
        final_head.putalpha(Image.fromarray(final_alpha))
    else:
        final_head = crop_nobg.convert("RGBA")
        
    if final_head.size != OUTPUT_CANVAS_SIZE:
        final_head = final_head.resize(OUTPUT_CANVAS_SIZE, Image.Resampling.LANCZOS)
        
    final_head.save(out_path, "PNG")
    for mp in mirror_paths:
        try:
            final_head.save(mp, "PNG")
        except Exception:
            pass
    print(f"   [OK] Textur exportiert (Smart RGBA + Skin-Bleed): {out_path}")

    # 6. Player Config JSON erstellen / aktualisieren
    final_hair, final_height = update_or_create_player_config(
        player_name,
        club_name,
        skin_hex,
        predicted_hair,
        hair_hex=hair_hex,
        preserve_hair=preserve_hair,
        custom_height_cm=custom_height_cm,
        custom_number=custom_number,
        custom_role=custom_role,
        custom_preferred_foot=custom_preferred_foot,
        league_name=league_name,
    )

    return {
        "name": player_name,
        "head_path": out_path,
        "height_cm": final_height,
        "skin_hex": skin_hex,
        "hair_type": final_hair,
        "hair_hex": hair_hex
    }


# --- MAIN LOOP ---
IGNORE_FOLDERS = {"logo", "logos", "wappen", "badges", "archive", "temp", ".done"}

def run_cropper(
    target_club: str = None,
    target_league: str = "bundesliga",
    target_player: str = None,
    auto_done: bool = False,
    force: bool = False,
    use_ligainsider: bool = False,
    align_mode: str = "elastic",
    preserve_hair: bool = False,
):
    """
    Hauptverarbeitungsroutine fuer Gesichter und Spielerkonfigurationen.
    Arbeitet primaer auf der neuen, kompakten leagues/-Struktur:
      leagues/<league>/<club>/
        assets/raw/ -> Originalportraets
        assets/heads/ -> Gecroppte 1024x1024 Alpha-Texturen & _squad_overview.png
        configs/club.json
        configs/players/<player>.json
    Bietet vollstaendige Rueckwaertskompatibilitaet und Synchronisation mit assets/heads/ und config/players/.
    """
    if use_ligainsider:
        try:
            from engine.scripts.ligainsider_scout import scout_club, LIGAINSIDER_CLUBS
            print(f"\n[LIGAINSIDER] Lade aktuelle Rohdaten & Spielerdaten von ligainsider.de...")
            eff_league = target_league if target_league and target_league.lower() != "all" else "bundesliga"
            if target_club:
                scout_club(target_club, crop=False, force=force, league=eff_league)
            else:
                for cid in LIGAINSIDER_CLUBS:
                    scout_club(cid, crop=False, force=force, league=eff_league)
        except Exception as e:
            print(f"[WARN] LigaInsider-Scouting fehlgeschlagen oder unterbrochen: {e}")

    found_any = False
    valid_exts = {".jpg", ".jpeg", ".png", ".webp"}

    # 1. Suche in leagues/
    leagues_to_scan = []
    if target_league and target_league.lower() != "all":
        leagues_to_scan.append(target_league.lower())
    elif os.path.isdir(LEAGUES_DIR):
        leagues_to_scan = [
            d for d in os.listdir(LEAGUES_DIR)
            if os.path.isdir(os.path.join(LEAGUES_DIR, d)) and not d.startswith(".")
        ]

    for league in leagues_to_scan:
        league_path = os.path.join(LEAGUES_DIR, league)
        if not os.path.isdir(league_path):
            continue

        club_dirs = [
            d for d in os.listdir(league_path)
            if os.path.isdir(os.path.join(league_path, d)) and d.lower() not in IGNORE_FOLDERS and not d.startswith(".")
        ]

        for club_name in sorted(club_dirs):
            if target_club and club_name.lower() != target_club.lower():
                continue

            club_dir = os.path.join(league_path, club_name)
            raw_dir = os.path.join(club_dir, "assets", "raw")
            heads_dir = os.path.join(club_dir, "assets", "heads")
            os.makedirs(heads_dir, exist_ok=True)

            img_files = []
            if os.path.isdir(raw_dir):
                img_files = sorted([
                    os.path.join(raw_dir, fn)
                    for fn in os.listdir(raw_dir)
                    if os.path.splitext(fn)[1].lower() in valid_exts and "_squad_overview" not in fn
                ])

            # Auch Legacy-Ordner pruefen, falls dort neue Bilder hinterlegt wurden
            legacy_club_dir = os.path.join(CLUBS_DIR, club_name)
            if os.path.isdir(legacy_club_dir):
                legacy_imgs = [
                    os.path.join(legacy_club_dir, fn)
                    for fn in os.listdir(legacy_club_dir)
                    if os.path.splitext(fn)[1].lower() in valid_exts and "_squad_overview" not in fn
                ]
                if legacy_imgs:
                    os.makedirs(raw_dir, exist_ok=True)
                    for limg in legacy_imgs:
                        dst_raw = os.path.join(raw_dir, os.path.basename(limg))
                        if not os.path.exists(dst_raw):
                            shutil.copy2(limg, dst_raw)
                            if dst_raw not in img_files:
                                img_files.append(dst_raw)
                    if auto_done:
                        legacy_done_dir = os.path.join(CLUBS_DIR, ".done", club_name)
                        os.makedirs(legacy_done_dir, exist_ok=True)
                        for limg in legacy_imgs:
                            shutil.move(limg, os.path.join(legacy_done_dir, os.path.basename(limg)))

            if not img_files:
                # Falls in raw keine Bilder sind, pruefe ob in heads bereits Bilder existieren
                if os.path.isdir(heads_dir):
                    existing_heads = [
                        os.path.join(heads_dir, fn)
                        for fn in os.listdir(heads_dir)
                        if os.path.splitext(fn)[1].lower() in valid_exts and "_squad_overview" not in fn
                    ]
                    if existing_heads:
                        img_files = existing_heads

            if img_files:
                found_any = True
                print(f"\n[LEAGUE: {league.upper()}] Verarbeite Club: {club_name} ({len(img_files)} Spieler/Portraets)")

                squad_items = []
                for img_path in sorted(img_files):
                    raw_name = os.path.splitext(os.path.basename(img_path))[0]
                    if "team" in raw_name.lower():
                        continue
                    player_name = clean_player_name(raw_name)
                    if target_player and player_name.lower() != target_player.lower():
                        continue
                    res = process_portrait(
                        img_path=img_path,
                        output_dir=heads_dir,
                        player_name=player_name,
                        club_name=club_name,
                        league_name=league,
                        force=force,
                        align_mode=align_mode,
                        preserve_hair=preserve_hair,
                    )
                    if res:
                        squad_items.append(res)

                if squad_items and not target_player:
                    generate_squad_overview(heads_dir, club_name, squad_items, league_name=league)

    # 2. Pruefe Legacy assets/clubs/ fuer Vereine, die noch nicht in leagues/ existieren
    if os.path.isdir(CLUBS_DIR):
        legacy_dirs = [
            d for d in os.listdir(CLUBS_DIR)
            if os.path.isdir(os.path.join(CLUBS_DIR, d)) and d.lower() not in IGNORE_FOLDERS and not d.startswith(".")
        ]
        for club_name in legacy_dirs:
            if target_club and club_name.lower() != target_club.lower():
                continue
            # Wenn Club bereits oben ueber leagues/ abgedeckt wurde, ueberspringen
            league_club_dir = os.path.join(LEAGUES_DIR, target_league or "bundesliga", club_name)
            if os.path.isdir(league_club_dir):
                continue

            club_folder = os.path.join(CLUBS_DIR, club_name)
            img_files = sorted([
                os.path.join(club_folder, fn)
                for fn in os.listdir(club_folder)
                if os.path.splitext(fn)[1].lower() in valid_exts and "_squad_overview" not in fn
            ])
            if img_files:
                found_any = True
                eff_league = target_league or "bundesliga"
                new_raw_dir = os.path.join(LEAGUES_DIR, eff_league, club_name, "assets", "raw")
                new_heads_dir = os.path.join(LEAGUES_DIR, eff_league, club_name, "assets", "heads")
                os.makedirs(new_raw_dir, exist_ok=True)
                os.makedirs(new_heads_dir, exist_ok=True)

                print(f"\n[MIGRATE & CROP] Verarbeite neuen Legacy-Club: {club_name} -> leagues/{eff_league}/{club_name}/")
                for img_p in img_files:
                    shutil.copy2(img_p, os.path.join(new_raw_dir, os.path.basename(img_p)))

                squad_items = []
                for img_path in img_files:
                    raw_name = os.path.splitext(os.path.basename(img_path))[0]
                    if "team" in raw_name.lower():
                        continue
                    player_name = clean_player_name(raw_name)
                    if target_player and player_name.lower() != target_player.lower():
                        continue
                    res = process_portrait(
                        img_path=img_path,
                        output_dir=new_heads_dir,
                        player_name=player_name,
                        club_name=club_name,
                        league_name=eff_league,
                        force=force,
                        align_mode=align_mode,
                        preserve_hair=preserve_hair,
                    )
                    if res:
                        squad_items.append(res)

                if squad_items and not target_player:
                    generate_squad_overview(new_heads_dir, club_name, squad_items, league_name=eff_league)

                if auto_done:
                    done_dir = os.path.join(CLUBS_DIR, ".done", club_name)
                    os.makedirs(done_dir, exist_ok=True)
                    for fn in os.listdir(club_folder):
                        shutil.move(os.path.join(club_folder, fn), os.path.join(done_dir, fn))

    if not found_any:
        print(f"[WARN] Keine Portraets oder Clubs gefunden (Target-Club: '{target_club}', League: '{target_league}').")


# ==============================================================================
# GLOBALER ARCHETYPEN-POOL-MODUS (Stilisierte 3D-Gesichter -> SSOT)
# ==============================================================================

def sample_stylized_skin_tone(
    aligned_rgb: np.ndarray,
    landmarks_json_path: Optional[Path | str] = None,
) -> tuple:
    """
    Sampelt einen robusten Hautton aus Wangen- und Stirn-ROI der 1024x1024 UV-Textur.
    Blendet harte 3D-Glanzlichter (oberes 15%-Perzentil) und tiefe Schatten (unteres 15%-Perzentil)
    aus und bildet den Median fuer einen nahtlosen Kopf-zu-Hals/Arme-Uebergang in Blender.
    Gibt (skin_hex, skin_rgb_srgb_list, skin_rgb_linear_list) zurueck.
    """
    from engine.blender_core.appearance_config import rgb255_to_hex, rgb255_to_linear
    from engine.blender_core.face_uv_warper import load_head_uv_landmarks

    h, w = aligned_rgb.shape[:2]
    try:
        ssot = load_head_uv_landmarks(landmarks_json_path)
        cx = float((ssot.get("symmetry") or {}).get("axis_x", 512.0))
        lms = ssot["landmarks"]
        eye_y = 0.5 * (float(lms["left_eye_center"][1]) + float(lms["right_eye_center"][1]))
        nose_y = float(lms["nose_tip"][1])
    except Exception:
        cx, eye_y, nose_y = 512.0, 535.0, 625.0

    sx = float(w) / 1024.0
    sy = float(h) / 1024.0

    def _patch(x0: float, x1: float, y0: float, y1: float) -> np.ndarray:
        ix0 = max(0, min(w - 1, int(round(x0 * sx))))
        ix1 = max(ix0 + 1, min(w, int(round(x1 * sx))))
        iy0 = max(0, min(h - 1, int(round(y0 * sy))))
        iy1 = max(iy0 + 1, min(h, int(round(y1 * sy))))
        p = aligned_rgb[iy0:iy1, ix0:ix1, :3]
        return p.reshape(-1, 3) if p.size > 0 else np.empty((0, 3), dtype=np.uint8)

    # Wangen links/rechts (Jochbein) + untere Stirn-Mitte (frei von Haaren/Bart)
    chunks = [
        _patch(cx - 135.0, cx - 75.0, eye_y + 24.0, nose_y + 22.0),
        _patch(cx + 75.0, cx + 135.0, eye_y + 24.0, nose_y + 22.0),
        _patch(cx - 70.0, cx + 70.0, eye_y - 84.0, eye_y - 40.0),
    ]
    non_empty = [c for c in chunks if len(c) > 0]
    if not non_empty:
        rgb = (216, 178, 156)
        return rgb255_to_hex(rgb), list(rgb), rgb255_to_linear(rgb)

    px = np.vstack(non_empty).astype(np.float64)
    lum = 0.299 * px[:, 0] + 0.587 * px[:, 1] + 0.114 * px[:, 2]

    # Basis-Ausschluss extremer Hintergrund-/Schattenpixel
    base_mask = (lum >= 28.0) & (lum <= 245.0)
    base_px = px[base_mask] if np.sum(base_mask) >= 30 else px
    base_lum = lum[base_mask] if np.sum(base_mask) >= 30 else lum

    # Perzentil-Trimming (15..85 %) gegen stilisierte Specular-Highlights & AO-Schatten
    p_lo, p_hi = np.percentile(base_lum, [15.0, 85.0])
    trim_mask = (base_lum >= p_lo) & (base_lum <= p_hi)
    valid = base_px[trim_mask] if np.sum(trim_mask) >= 20 else base_px

    med = np.median(valid, axis=0)
    rgb = (
        max(0, min(255, int(round(med[0])))),
        max(0, min(255, int(round(med[1])))),
        max(0, min(255, int(round(med[2])))),
    )
    return rgb255_to_hex(rgb), list(rgb), rgb255_to_linear(rgb)


def generate_face_archetypes_grid(
    items: list,
    grid_path: Path,
    failed_items: Optional[list] = None,
    project_root: Optional[Path] = None,
) -> Path:
    """
    Erzeugt das Kontroll-Overview-Sheet (`assets/ui/face_archetypes_grid.png`)
    fuer die visuelle Pruefung von Landmark-/UV-Alignment und gesampeltem Hautton.
    """
    from config.path_resolver import load_ui_font

    root = project_root or ROOT_DIR
    grid_path.parent.mkdir(parents=True, exist_ok=True)
    failed_list = failed_items or []

    cols = min(8, max(1, len(items))) if items else 1
    rows = max(1, (len(items) + cols - 1) // cols) if items else 1
    cell_w, cell_h = 240, 295
    thumb_sz = 196
    margin = 24
    header_h = 84

    total_w = margin * 2 + cols * cell_w
    total_h = margin * 2 + header_h + rows * cell_h
    canvas = Image.new("RGBA", (total_w, total_h), (16, 20, 28, 255))
    draw = ImageDraw.Draw(canvas)

    font_title = load_ui_font(28, project_root=root)
    font_sub = load_ui_font(14, project_root=root)
    font_id = load_ui_font(15, project_root=root)
    font_meta = load_ui_font(12, project_root=root)

    draw.text(
        (margin, margin),
        f"OVERTURBO STYLIZED FACE ARCHETYPES QC GRID ({len(items)} OK, {len(failed_list)} FAILED)",
        fill=(248, 250, 252, 255),
        font=font_title,
    )
    draw.text(
        (margin, margin + 40),
        "1024x1024 Blender UV-Map Alignment + Median-Hautton-Sampling (config/face_archetypes.json)",
        fill=(148, 163, 184, 255),
        font=font_sub,
    )
    draw.line([(margin, margin + 70), (total_w - margin, margin + 70)], fill=(51, 65, 85, 255), width=2)

    for idx, item in enumerate(items):
        r, c = idx // cols, idx % cols
        x0 = margin + c * cell_w
        y0 = margin + header_h + r * cell_h
        draw.rounded_rectangle(
            [x0 + 4, y0 + 4, x0 + cell_w - 8, y0 + cell_h - 8],
            radius=10,
            fill=(26, 32, 44, 255),
            outline=(51, 65, 85, 255),
            width=1,
        )
        thumb_p = Path(item["thumb_abs"])
        if thumb_p.is_file():
            try:
                th = Image.open(thumb_p).convert("RGBA").resize((thumb_sz, thumb_sz), Image.Resampling.LANCZOS)
                canvas.paste(th, (x0 + (cell_w - thumb_sz) // 2, y0 + 12), th)
            except Exception:
                pass

        info_y = y0 + thumb_sz + 20
        draw.text((x0 + 14, info_y), str(item["id"]), fill=(248, 250, 252, 255), font=font_id)
        skin_hex = str(item.get("skin_hex") or "#D8B29C")
        try:
            draw.rectangle([x0 + 14, info_y + 24, x0 + 30, info_y + 40], fill=skin_hex, outline=(203, 213, 225, 255))
        except Exception:
            pass
        draw.text((x0 + 36, info_y + 24), f"{skin_hex} | {item.get('detector', 'mp')}", fill=(148, 163, 184, 255), font=font_meta)
        res_px = item.get("max_anchor_residual_px", 0.0)
        draw.text((x0 + 14, info_y + 44), f"anchors={item.get('active_anchors', 0)} res={res_px}px", fill=(100, 116, 139, 255), font=font_meta)

    canvas.save(grid_path, "PNG")
    print(f"[ARCHETYPES] Kontroll-Grid gespeichert: {grid_path}")
    return grid_path


def run_archetypes_cropper(
    archetypes_dir: str | Path,
    min_confidence: float = 0.25,
    force: bool = False,
    project_root: Optional[Path | str] = None,
) -> dict:
    """
    Globaler Archetypen-Pool-Modus fuer stilisierte 3D-Gesichter:
      - Eingabe:  <archetypes_dir> (z.B. assets/face_archetypes/raw/arch_01.png .. arch_32.png)
      - Ausgabe:  assets/face_archetypes/cropped/<arch_id>.png (1024x1024 Blender-UV RGBA + Skin-Bleed)
                  assets/ui/face_thumbs/<arch_id>.png (256x256 UI-Thumbnail)
                  assets/ui/face_archetypes_grid.png (Kontroll-Overview-Sheet)
                  config/face_archetypes.json (SSOT mit relativen Dateinamen + Hautton-RGB)
    """
    from engine.blender_core.appearance_config import (
        DEFAULT_CROPPED_REL_DIR,
        DEFAULT_GRID_REL_PATH,
        DEFAULT_THUMBS_REL_DIR,
        load_face_archetypes,
        normalize_archetype_id,
        save_face_archetypes,
    )
    from engine.blender_core.face_uv_warper import (
        align_face_elastic_to_uv,
        build_anatomical_face_alpha_mask,
        detect_beard_in_aligned_face,
    )

    root = Path(project_root).resolve() if project_root else ROOT_DIR
    raw_dir = Path(archetypes_dir)
    if not raw_dir.is_absolute():
        raw_dir = (root / raw_dir).resolve()

    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Archetypen-Eingabeordner nicht gefunden: {raw_dir}")

    cropped_dir = root / DEFAULT_CROPPED_REL_DIR
    thumbs_dir = root / DEFAULT_THUMBS_REL_DIR
    grid_path = root / DEFAULT_GRID_REL_PATH
    cropped_dir.mkdir(parents=True, exist_ok=True)
    thumbs_dir.mkdir(parents=True, exist_ok=True)

    valid_exts = {".png", ".jpg", ".jpeg", ".webp"}
    arch_id_re = re.compile(r"^arch_\d+$")
    ignored_tokens = ("grid", "overview", "sheet", "contact", "preview")

    raw_candidates = sorted(
        [p for p in raw_dir.iterdir() if p.is_file() and p.suffix.lower() in valid_exts],
        key=lambda p: p.name.lower(),
    )
    img_files = []
    for p in raw_candidates:
        norm_stem = normalize_archetype_id(p.stem)
        if any(tok in norm_stem for tok in ignored_tokens) or not arch_id_re.match(norm_stem):
            print(f"[ARCHETYPES][SKIP] Ignoriere Nicht-Archetyp-Datei: {p.name} (erwartet: arch_XX.jpg/.png)")
            continue
        img_files.append(p)

    print(f"\n======================================================================")
    print(f"[ARCHETYPES] Starte Pool-Cropper: {len(img_files)} Datei(en) in {raw_dir}")
    print(f"             min_confidence={min_confidence:.2f} | force={force}")
    print(f"======================================================================")

    ssot_payload = load_face_archetypes(project_root=root)
    ssot_payload["cropped_dir"] = DEFAULT_CROPPED_REL_DIR
    ssot_payload["thumbs_dir"] = DEFAULT_THUMBS_REL_DIR
    ssot_payload["grid_path"] = DEFAULT_GRID_REL_PATH
    archetypes_map = {
        k: v
        for k, v in (ssot_payload.get("archetypes") or {}).items()
        if arch_id_re.match(str(k)) and not any(tok in str(k) for tok in ignored_tokens)
    }
    ssot_payload["archetypes"] = archetypes_map

    processed_items = []
    skipped_items = []
    failed_items = []

    for img_path in img_files:
        arch_id = normalize_archetype_id(img_path.stem)
        if not arch_id:
            failed_items.append({"file": img_path.name, "reason": "invalid_archetype_id"})
            print(f"[ARCHETYPES][ERROR] Ungueltige Archetyp-ID aus Dateiname '{img_path.name}' — uebersprungen.")
            continue

        cropped_out = cropped_dir / f"{arch_id}.png"
        thumb_out = thumbs_dir / f"{arch_id}.png"

        if not force and cropped_out.is_file() and thumb_out.is_file() and arch_id in archetypes_map:
            entry = archetypes_map[arch_id]
            print(f"   [SKIP-CACHED] {arch_id} (bereits gecroppt: {entry.get('skin_hex')})")
            skipped_items.append(arch_id)
            processed_items.append({**entry, "thumb_abs": str(thumb_out)})
            continue

        try:
            pil_raw = ImageOps.exif_transpose(Image.open(img_path)).convert("RGB")
            img_rgb = np.array(pil_raw)
        except Exception as exc:
            reason = f"image_load_error: {exc}"
            failed_items.append({"file": img_path.name, "arch_id": arch_id, "reason": reason})
            print(f"[ARCHETYPES][ERROR] {arch_id} ({img_path.name}): Bild konnte nicht geladen werden: {exc}")
            continue

        ih, iw = img_rgb.shape[:2]
        aligned_rgb, warp_diag = align_face_elastic_to_uv(img_rgb, min_confidence=min_confidence)
        detector_used = str(warp_diag.get("detector") or "none")

        if detector_used == "none":
            # Fallback auf MTCNN bei sehr stark stilisierten Gesichtern
            try:
                detector = get_detector()
                faces = detector.detect_faces(img_rgb)
                if faces:
                    main_face = max(faces, key=lambda f: f["box"][2] * f["box"][3])
                    aligned_rgb, warp_diag = align_face_elastic_to_uv(
                        img_rgb,
                        mtcnn_face_info=main_face,
                        min_confidence=min_confidence,
                    )
                    detector_used = str(warp_diag.get("detector") or "none")
            except Exception as mt_exc:
                print(f"   [ARCHETYPES][WARN] MTCNN-Fallback fuer {arch_id} fehlgeschlagen: {mt_exc}")

        if detector_used == "none":
            reason = (
                f"no_face_detected (size={iw}x{ih}, min_confidence={min_confidence:.2f}; "
                "Tipp: --min-confidence senken z.B. 0.15 oder frontalen Zuschnitt pruefen)"
            )
            failed_items.append({"file": img_path.name, "arch_id": arch_id, "reason": reason})
            print(f"[ARCHETYPES][ERROR] {arch_id} ({img_path.name}): KEIN GESICHT ERKANNT! {reason}")
            continue

        skin_hex, skin_rgb_srgb, skin_rgb_linear = sample_stylized_skin_tone(aligned_rgb)

        # Anatomische Super-Ellipsen-Alpha-Maske + sanfter Nacken-Fade + Skin-Bleed
        oval_alpha = build_anatomical_face_alpha_mask(canvas_size=OUTPUT_CANVAS_SIZE)
        neck_fade = np.ones((OUTPUT_CANVAS_SIZE[1], OUTPUT_CANVAS_SIZE[0]), dtype=np.float32)
        for y_row in range(860, OUTPUT_CANVAS_SIZE[1]):
            neck_fade[y_row, :] = max(0.0, 1.0 - (y_row - 860) / float(OUTPUT_CANVAS_SIZE[1] - 860))
        final_alpha_f = np.clip(oval_alpha * neck_fade, 0.0, 1.0)
        final_alpha_u8 = (final_alpha_f * 255.0).astype(np.uint8)

        # Skin-Bleed RGB: Ausserhalb der Maske weich auf den gesampelten Hautton auslaufen lassen
        skin_bg = np.zeros_like(aligned_rgb, dtype=np.float32)
        skin_bg[:, :, 0] = float(skin_rgb_srgb[0])
        skin_bg[:, :, 1] = float(skin_rgb_srgb[1])
        skin_bg[:, :, 2] = float(skin_rgb_srgb[2])
        a3 = final_alpha_f[:, :, None]
        blended_rgb = np.clip(aligned_rgb.astype(np.float32) * a3 + skin_bg * (1.0 - a3), 0, 255).astype(np.uint8)

        final_rgba = np.dstack([blended_rgb, final_alpha_u8])
        Image.fromarray(final_rgba, mode="RGBA").save(cropped_out, "PNG")

        # Automatische Bart-Erkennung fuer die prozedurale Koteletten-/Kiefer-Bruecke auf MAT_skin
        beard_info = detect_beard_in_aligned_face(final_rgba)

        # 256x256 UI-Thumbnail (enger Gesichtsfokus fuer schnelle Erkennbarkeit im Appearance-Picker)
        face_crop = Image.fromarray(blended_rgb, mode="RGB").crop((256, 360, 768, 872))
        thumb_img = face_crop.resize((256, 256), Image.Resampling.LANCZOS)
        thumb_img.save(thumb_out, "PNG")

        label = arch_id.replace("_", " ").title()
        entry = {
            "id": arch_id,
            "label": label,
            "cropped_file": f"{arch_id}.png",
            "thumb_file": f"{arch_id}.png",
            "skin_hex": skin_hex,
            "skin_rgb_srgb": skin_rgb_srgb,
            "skin_rgb_linear": skin_rgb_linear,
            "has_beard": bool(beard_info.get("has_beard", False)),
            "beard_hex": beard_info.get("beard_hex"),
            "beard_density": float(beard_info.get("beard_density", 0.0)),
            "align_method": "mediapipe_tps" if detector_used == "mediapipe" else detector_used,
            "detector": detector_used,
            "active_anchors": int(warp_diag.get("active_anchors", 0)),
            "max_anchor_residual_px": float(warp_diag.get("max_anchor_residual_px", 0.0)),
            "min_confidence": round(float(min_confidence), 3),
        }
        archetypes_map[arch_id] = entry
        processed_items.append({**entry, "thumb_abs": str(thumb_out)})
        beard_tag = f"beard={entry['beard_hex']}({entry['beard_density']:.2f})" if entry["has_beard"] else "beard=none"
        print(
            f"   [OK] {arch_id}: skin={skin_hex} | {beard_tag} | detector={detector_used} "
            f"(anchors={entry['active_anchors']}, res={entry['max_anchor_residual_px']}px)"
        )

    # Sortiert in config/face_archetypes.json speichern
    ssot_payload["archetypes"] = dict(sorted(archetypes_map.items()))
    cfg_written = save_face_archetypes(ssot_payload, project_root=root)

    if processed_items:
        generate_face_archetypes_grid(processed_items, grid_path, failed_items=failed_items, project_root=root)

    print(f"\n[ARCHETYPES] Diagnose-Report:")
    print(f"   Verarbeitet/OK:  {len(processed_items)} (davon cached: {len(skipped_items)})")
    print(f"   Fehlgeschlagen:  {len(failed_items)}")
    print(f"   SSOT Config:     {cfg_written}")
    if failed_items:
        print("   --- FEHLERDETAILS ---")
        for fi in failed_items:
            print(f"   [FAIL] {fi.get('file')}: {fi.get('reason')}")

    return {
        "processed": len(processed_items),
        "skipped_cached": len(skipped_items),
        "failed": failed_items,
        "config_path": str(cfg_written),
        "grid_path": str(grid_path) if processed_items else None,
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description="Overturbo Team Cropper & Face Alignment Pipeline (leagues/ SSOT + Archetype Pool)"
    )
    parser.add_argument(
        "club_pos",
        nargs="?",
        default=None,
        help="Optional: Club Identifier (z.B. werder_bremen, vfb_stuttgart)",
    )
    parser.add_argument(
        "--club",
        "-c",
        dest="club_opt",
        default=None,
        help="Club Identifier (z.B. werder_bremen)",
    )
    parser.add_argument(
        "--player",
        "-p",
        default=None,
        help="Optional: Nur einen bestimmten Spieler verarbeiten (z.B. arthur)",
    )
    parser.add_argument(
        "--league",
        "-l",
        default="bundesliga",
        help="Liga (Standard: bundesliga, oder 'all')",
    )
    parser.add_argument(
        "--force",
        "-f",
        action="store_true",
        help="Erzwingt Neuberechnung von Landmark-Alignment & Rembg Freistellung",
    )
    parser.add_argument(
        "--auto-done",
        "--done",
        action="store_true",
        help="Verschiebt verarbeitete Legacy-Dateien in .done Ordner",
    )
    parser.add_argument(
        "--ligainsider",
        "--scout",
        action="store_true",
        help="Laedt vor dem Croppen fehlende/aktuelle Bilder & Metadaten live von ligainsider.de herunter",
    )
    parser.add_argument(
        "--align-mode",
        choices=["elastic", "rigid"],
        default="elastic",
        help="Gesichts-Alignment: 'elastic' (2-Stufen MediaPipe+TPS SSOT, Default) oder 'rigid' (Legacy 5-Punkt)",
    )
    parser.add_argument(
        "--preserve-hair",
        action="store_true",
        help="Schuetzt bereits gesetzte hair.type & hair.tint_hex auch bei --force (ideal fuer Liga-Re-Crop nach Hair-Picker)",
    )
    parser.add_argument(
        "--archetypes-dir",
        default=None,
        help="Globaler Archetypen-Pool-Modus: Verarbeitet alle stilisierten Gesichter im Ordner (z.B. assets/face_archetypes/raw)",
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.25,
        help="MediaPipe Face-Detection Mindest-Konfidenz im Archetypen-Pool-Modus (Default: 0.25 fuer stilisierte 3D-Gesichter)",
    )
    args = parser.parse_args()
    if args.archetypes_dir:
        run_archetypes_cropper(
            archetypes_dir=args.archetypes_dir,
            min_confidence=args.min_confidence,
            force=args.force,
        )
    else:
        target_club = args.club_opt or args.club_pos
        run_cropper(
            target_club=target_club,
            target_league=args.league,
            target_player=args.player,
            auto_done=args.auto_done,
            force=args.force,
            use_ligainsider=args.ligainsider,
            align_mode=args.align_mode,
            preserve_hair=args.preserve_hair,
        )
