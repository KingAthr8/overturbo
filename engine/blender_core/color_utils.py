# engine/core/color_utils.py
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple, Union

_HEX_KEYS = ("tint_hex", "hex", "color", "colour", "value", "rgb_hex", "skin_hex")

def _extract_hex_value(x: Any) -> Any:
    """Best-effort extraction of a hex-like value from common config shapes.

    We accept:
      - "#rrggbb" / "rrggbb"
      - dicts like {"tint_hex": "#a13f22", "tint_factor": 0.2}
      - dicts like {"hex": "..."} or {"color": "..."}
      - nested dicts where one of the known keys exists
    """
    if x is None:
        return None

    # Unwrap single-item containers occasionally produced by tooling
    if isinstance(x, (list, tuple)) and len(x) == 1:
        x = x[0]

    if isinstance(x, dict):
        # direct hit
        for k in _HEX_KEYS:
            if k in x:
                return x.get(k)
        # nested search (shallow)
        for v in x.values():
            if isinstance(v, dict):
                for k in _HEX_KEYS:
                    if k in v:
                        return v.get(k)
        # nothing found -> return original to surface a helpful error later
        return x

    return x


def normalize_hex(x: Optional[Any]) -> Optional[str]:
    """Normalize a color value into a 6-char lowercase RGB hex string (no leading '#').

    Returns None if it can't be normalized.
    """
    x = _extract_hex_value(x)
    if x is None:
        return None

    s = str(x).strip()

    # common sentinel strings
    if s.lower() in ("", "none", "null"):
        return None

    if s.startswith("#"):
        s = s[1:]

    # allow 6 or 8; if 8, keep RGB only (alpha handled elsewhere if needed)
    if len(s) == 6:
        return s.lower()
    if len(s) == 8:
        return s[:6].lower()

    return None


def srgb_to_linear(c: float) -> float:
    """Konvertiert einen sRGB-Wert (0.0 bis 1.0) in den linearen Farbraum (Blender Standard)"""
    if c <= 0.04045:
        return c / 12.92
    else:
        return ((c + 0.055) / 1.055) ** 2.4


def hex_to_rgba01(hex_str: Any) -> Tuple[float, float, float, float]:
    """Convert hex color to RGBA floats in [0..1] in Linear color space."""
    s = normalize_hex(hex_str)
    if not s or len(s) != 6:
        raise ValueError(f"Invalid hex (expected '#rrggbb' or dict with tint_hex/hex): {hex_str!r}")
    r = int(s[0:2], 16) / 255.0
    g = int(s[2:4], 16) / 255.0
    b = int(s[4:6], 16) / 255.0
    
    # Umrechnung für Blender's internen Shader
    r_lin = srgb_to_linear(r)
    g_lin = srgb_to_linear(g)
    b_lin = srgb_to_linear(b)

    return (r_lin, g_lin, b_lin, 1.0)


def resolve_color(value: Any, palette: Optional[Dict[str, Any]] = None) -> str:
    """Resolve a color value to a hex string WITH leading '#'.

    value may be:
      - direct hex ("#ff00aa" or "ff00aa")
      - a dict like {"tint_hex": "#a13f22"}
      - palette key ("skin_01") if palette provided and palette["colors"][key] exists
    """
    if value is None:
        raise ValueError("resolve_color got None")

    value = _extract_hex_value(value)
    s = str(value).strip()

    # direct hex?
    n = normalize_hex(s)
    if n:
        return "#" + n

    # palette key?
    if palette:
        colors = palette.get("colors") or palette.get("Colours") or palette.get("colors_hex") or {}
        if s in colors:
            n2 = normalize_hex(colors[s])
            if not n2:
                raise ValueError(f"Palette key '{s}' exists but invalid hex: {colors[s]!r}")
            return "#" + n2

    raise ValueError(f"resolve_color: not a hex and not in palette: {value!r}")


def resolve_kit_hexes_v2(clubs: Dict[str, Any], club_id: str, kit_id: str) -> Dict[str, Any]:
    """Resolve kit color and pattern entries from clubs config.

    Supports:
      A) clubs[club_id][kit_id] -> {shirt/shorts/socks/trim/...}
      B) clubs[club_id]["kits"][kit_id] -> {shirt/...}

    Values may be direct hex OR palette keys (handled later by resolve_color()).
    Here we return raw strings (not normalized) to keep flexibility.
    """
    if not isinstance(clubs, dict):
        return {
            "shirt": None, "shorts": None, "socks": None, "trim": None,
            "shirt_secondary": None, "sleeve_color": None, "trim_color": None,
            "shirt_pattern": "solid", "shirt_pattern_id": 0.0,
            "ring_y": 0.62, "ring_height": 0.16, "ring_back": 0.0,
            "stripe_scale": 6.0, "back_number_patch": 1.0,
            "shorts_trim": None, "shorts_pattern": 0.0,
            "socks_trim": None, "socks_pattern": 0.0,
            "captain_armband": None,
        }

    club = clubs.get(club_id) or clubs.get(club_id.lower()) or {}
    if not isinstance(club, dict):
        club = {}

    kits = club.get("kits")
    target_kits = [kit_id]
    if kit_id in ("gk", "gk_home"):
        target_kits = ["gk_home", "gk"] if kit_id == "gk_home" else ["gk", "gk_home"]
    elif kit_id == "gk_away":
        target_kits = ["gk_away", "away"]

    kit = {}
    if isinstance(kits, dict):
        for tk in target_kits:
            if tk in kits and isinstance(kits.get(tk), dict):
                kit = kits.get(tk) or {}
                break
    if not kit and isinstance(club, dict):
        for tk in target_kits:
            if tk in club and isinstance(club.get(tk), dict):
                kit = club.get(tk) or {}
                break

    def _get(k: str) -> Optional[str]:
        v = kit.get(k)
        if v is None:
            return None
        vv = str(_extract_hex_value(v)).strip()
        return vv if vv else None

    raw_pat = str(kit.get("shirt_pattern") or kit.get("pattern") or "solid").strip().lower()
    pattern_map = {
        "solid": 0.0,
        "chest_ring": 1.0,
        "brustring": 1.0,
        "vertical_stripes": 2.0,
        "stripes": 2.0,
        "laengsstreifen": 2.0,
        "hoops": 3.0,
        "querstreifen": 3.0,
        "contrast_sleeves": 4.0,
        "sleeves": 4.0,
        "kontrast_aermel": 4.0,
        "sash": 5.0,
        "schaerpe": 5.0,
        "half_split": 6.0,
        "center_band": 6.0,
        "mittelbalken": 6.0,
    }
    pat_id = pattern_map.get(raw_pat)
    if pat_id is None:
        try:
            pat_id = float(raw_pat)
        except ValueError:
            pat_id = 0.0

    shorts_trim_val = _get("shorts_trim")
    socks_trim_val = _get("socks_trim")

    shorts_pat = kit.get("shorts_pattern")
    if shorts_pat is not None:
        try:
            shorts_pat_val = float(shorts_pat)
        except (ValueError, TypeError):
            shorts_pat_val = 1.0 if shorts_trim_val else 0.0
    else:
        shorts_pat_val = 1.0 if shorts_trim_val else 0.0

    socks_pat = kit.get("socks_pattern")
    if socks_pat is not None:
        try:
            socks_pat_val = float(socks_pat)
        except (ValueError, TypeError):
            socks_pat_val = 1.0 if socks_trim_val else 0.0
    else:
        socks_pat_val = 1.0 if socks_trim_val else 0.0

    back_num_patch = kit.get("back_number_patch")
    if back_num_patch is not None:
        try:
            back_patch_val = 1.0 if (back_num_patch is True or float(back_num_patch) > 0.5) else 0.0
        except (ValueError, TypeError):
            back_patch_val = 1.0
    else:
        back_patch_val = 1.0

    return {
        "shirt": _get("shirt"),
        "shorts": _get("shorts"),
        "socks": _get("socks"),
        "trim": _get("trim"),
        "numbers_color": _get("numbers_color"),
        "club_badge": _get("club_badge"),
        "shirt_secondary": _get("shirt_secondary") or _get("secondary_color") or _get("secondary"),
        "sleeve_color": _get("sleeve_color") or _get("sleeves"),
        "trim_color": _get("trim_color") or _get("trim"),
        "shirt_pattern": raw_pat,
        "shirt_pattern_id": pat_id,
        "ring_y": float(kit.get("ring_y", 0.62)),
        "ring_height": float(kit.get("ring_height", 0.16)),
        "ring_back": float(kit.get("ring_back", 0.0)),
        "stripe_scale": float(kit.get("stripe_scale", 6.0)),
        "back_number_patch": back_patch_val,
        "shorts_trim": shorts_trim_val,
        "shorts_pattern": shorts_pat_val,
        "socks_trim": socks_trim_val,
        "socks_pattern": socks_pat_val,
        "captain_armband": _get("captain_armband") or _get("armband") or _get("armband_color"),
    }


_NAMED_NUMBER_RGB = {
    "red": (220, 5, 45),
    "crimson": (195, 20, 31),
    "blue": (0, 75, 147),
    "navy": (20, 35, 75),
    "yellow": (253, 225, 0),
    "gold": (212, 175, 55),
    "green": (0, 125, 72),
    "orange": (235, 105, 20),
}


def _paeth_predictor(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def _tint_white_rgba_png_stdlib(src_path: str, out_path: str, rgb: tuple[int, int, int]) -> None:
    """
    Färbt ein 8-Bit-RGBA-PNG (z.B. assets/numbers/white/<num>.png) rein mit Python-Stdlib
    (`struct` + `zlib`) um — ohne `PIL`/`Pillow`, sodass es auch in Blenders Python läuft.
    """
    import struct
    import zlib

    with open(src_path, "rb") as f:
        data = f.read()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Ungueltige PNG-Signatur: {src_path}")

    pos = 8
    width = height = bit_depth = color_type = 0
    idat_parts: list[bytes] = []
    while pos + 8 <= len(data):
        length, ctype = struct.unpack(">I4s", data[pos:pos + 8])
        chunk_data = data[pos + 8:pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            width, height, bit_depth, color_type, comp, flt, interlace = struct.unpack(">IIBBBBB", chunk_data)
            if bit_depth != 8 or color_type != 6 or comp != 0 or flt != 0 or interlace != 0:
                raise ValueError(f"Erwarte 8-Bit RGBA PNG ohne Interlacing: {src_path}")
        elif ctype == b"IDAT":
            idat_parts.append(chunk_data)
        elif ctype == b"IEND":
            break

    raw = zlib.decompress(b"".join(idat_parts))
    stride = width * 4
    prev = bytes(stride)
    r_bytes = bytes([rgb[0]]) * width
    g_bytes = bytes([rgb[1]]) * width
    b_bytes = bytes([rgb[2]]) * width
    out_raw = bytearray()

    idx = 0
    for _ in range(height):
        ftype = raw[idx]
        row = bytearray(raw[idx + 1:idx + 1 + stride])
        idx += 1 + stride
        if ftype == 1:
            for i in range(4, stride):
                row[i] = (row[i] + row[i - 4]) & 0xFF
        elif ftype == 2:
            for i in range(stride):
                row[i] = (row[i] + prev[i]) & 0xFF
        elif ftype == 3:
            for i in range(stride):
                left = row[i - 4] if i >= 4 else 0
                row[i] = (row[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif ftype == 4:
            for i in range(stride):
                a = row[i - 4] if i >= 4 else 0
                b = prev[i]
                c = prev[i - 4] if i >= 4 else 0
                row[i] = (row[i] + _paeth_predictor(a, b, c)) & 0xFF
        elif ftype != 0:
            raise ValueError(f"Unbekannter PNG-Filtertyp {ftype}: {src_path}")

        prev = bytes(row)
        row[0::4] = r_bytes
        row[1::4] = g_bytes
        row[2::4] = b_bytes
        out_raw.append(0)
        out_raw.extend(row)

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    idat = zlib.compress(bytes(out_raw), 6)
    tmp_out = f"{out_path}.tmp"
    with open(tmp_out, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(_chunk(b"IHDR", ihdr))
        f.write(_chunk(b"IDAT", idat))
        f.write(_chunk(b"IEND", b""))
    import os
    os.replace(tmp_out, out_path)


def resolve_number_texture_path(
    assets_root: str,
    numbers_color: str | None,
    player_number: int | str,
    shirt_hex: str | None = None,
) -> str:
    """
    Löst die Rückennummer-Textur auf (white/black direkt, oder dynamisches Tinting
    für benannte Farben wie 'red' sowie #RRGGBB-Hex-Codes aus white/<num>.png).
    """
    import os
    raw = str(numbers_color or "white").strip()
    clean = raw.lower()
    num_str = "" if player_number is None else str(player_number).strip()
    if num_str.lower() in ("", "0", "none", "null"):
        empty_path = os.path.join(assets_root, "empty.png")
        if os.path.isfile(empty_path):
            return empty_path
    direct = os.path.join(assets_root, "numbers", clean, f"{num_str}.png")
    if os.path.isfile(direct):
        return direct

    rgb: tuple[int, int, int] | None = _NAMED_NUMBER_RGB.get(clean)
    cache_dir_name = clean
    if rgb is None and clean.startswith("#") and len(clean) == 7:
        try:
            rgb = (int(clean[1:3], 16), int(clean[3:5], 16), int(clean[5:7], 16))
            cache_dir_name = f"hex_{clean[1:]}"
        except ValueError:
            rgb = None

    white_src = os.path.join(assets_root, "numbers", "white", f"{num_str}.png")
    if rgb is not None and os.path.isfile(white_src):
        out_dir = os.path.join(assets_root, "numbers", cache_dir_name)
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f"{num_str}.png")
        if not os.path.isfile(out_path):
            _tint_white_rgba_png_stdlib(white_src, out_path, rgb)
        return out_path

    # Sicherer Luminanz-Fallback (nie nicht-existierenden Pfad an Blender geben)
    fallback_dir = "white"
    if isinstance(shirt_hex, str) and shirt_hex.startswith("#") and len(shirt_hex) == 7:
        try:
            sr, sg, sb = int(shirt_hex[1:3], 16), int(shirt_hex[3:5], 16), int(shirt_hex[5:7], 16)
            if (0.299 * sr + 0.587 * sg + 0.114 * sb) > 175.0:
                fallback_dir = "black"
        except ValueError:
            pass
    fb_path = os.path.join(assets_root, "numbers", fallback_dir, f"{num_str}.png")
    if os.path.isfile(fb_path):
        return fb_path
    return direct
