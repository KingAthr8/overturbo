#!/usr/bin/env bash
# ==============================================================================
# OverTurbo — Google Colab L4 1-Spieler Haertetest (8-Way Batch Pre-Render)
# ==============================================================================
# Verwendung:
#   bash colab_test_1player.sh                                           # Default: werder_bremen / friedl / home_plus_gk / photo
#   bash colab_test_1player.sh bayer_leverkusen wirtz --face-mode photo
#   bash colab_test_1player.sh bayer_leverkusen wirtz --face-mode stylized
#   WORKERS=6 GPU_BACKEND=opengl bash colab_test_1player.sh werder_bremen friedl
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${OVERTURBO_REPO_ROOT:-$SCRIPT_DIR}"
ENV_FILE="/content/overturbo_colab_env.sh"

# Persistierte Colab-Umgebung laden (falls vorhanden)
if [ -f "${ENV_FILE}" ]; then
    # shellcheck disable=SC1090
    source "${ENV_FILE}"
fi

export OVERTURBO_BLENDER_EXE="${OVERTURBO_BLENDER_EXE:-/content/blender/blender}"
export OVERTURBO_PYTHON_EXE="${OVERTURBO_PYTHON_EXE:-/usr/bin/python3}"
export __EGL_VENDOR_LIBRARY_FILENAMES="${__EGL_VENDOR_LIBRARY_FILENAMES:-/usr/share/glvnd/egl_vendor.d/10_nvidia.json}"

CLUB="werder_bremen"
PLAYER="friedl"
KIT_MODE="home_plus_gk"
FACE_MODE="${FACE_MODE:-photo}"
WORKERS="${WORKERS:-4}"
GPU_BACKEND="${GPU_BACKEND:-opengl}"
CAMERAS="${CAMERAS:-8way}"
FORCE_FLAG="${FORCE_FLAG:---force}"

POS_ARGS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --face-mode)
            FACE_MODE="${2:?Fehlender Wert fuer --face-mode (photo|stylized)}"
            shift 2
            ;;
        --face-mode=*)
            FACE_MODE="${1#*=}"
            shift
            ;;
        --workers)
            WORKERS="${2:?Fehlender Wert fuer --workers}"
            shift 2
            ;;
        --gpu-backend)
            GPU_BACKEND="${2:?Fehlender Wert fuer --gpu-backend}"
            shift 2
            ;;
        --kit-mode)
            KIT_MODE="${2:?Fehlender Wert fuer --kit-mode}"
            shift 2
            ;;
        *)
            POS_ARGS+=("$1")
            shift
            ;;
    esac
done

if [ "${#POS_ARGS[@]}" -ge 1 ]; then CLUB="${POS_ARGS[0]}"; fi
if [ "${#POS_ARGS[@]}" -ge 2 ]; then PLAYER="${POS_ARGS[1]}"; fi
if [ "${#POS_ARGS[@]}" -ge 3 ]; then KIT_MODE="${POS_ARGS[2]}"; fi
if [ "${#POS_ARGS[@]}" -ge 4 ]; then FACE_MODE="${POS_ARGS[3]}"; fi

if [ "${FACE_MODE}" != "photo" ] && [ "${FACE_MODE}" != "stylized" ]; then
    echo "[ERROR] Ungueltiger --face-mode '${FACE_MODE}'. Erlaubt: photo | stylized" >&2
    exit 1
fi

ACTIONS_SUBDIR="actions"
if [ "${FACE_MODE}" = "stylized" ]; then
    ACTIONS_SUBDIR="actions_stylized"
fi

cd "${REPO_ROOT}"

echo "========================================================================"
echo "[OverTurbo 1-Player L4 Stress-Test]"
echo "  Repo:        ${REPO_ROOT}"
echo "  Club:        ${CLUB}"
echo "  Player:      ${PLAYER}"
echo "  Kit-Mode:    ${KIT_MODE}"
echo "  Face-Mode:   ${FACE_MODE} (Cache: assets/${ACTIONS_SUBDIR})"
echo "  Cameras:     ${CAMERAS}"
echo "  GPU-Backend: ${GPU_BACKEND}"
echo "  Workers:     ${WORKERS}"
echo "  Blender:     ${OVERTURBO_BLENDER_EXE}"
echo "  Python:      ${OVERTURBO_PYTHON_EXE}"
echo "========================================================================"

if [ ! -x "${OVERTURBO_BLENDER_EXE}" ]; then
    echo "[ERROR] Blender nicht gefunden: ${OVERTURBO_BLENDER_EXE}. Bitte zuerst colab_bootstrap.sh ausfuehren!" >&2
    exit 1
fi

if [ ! -f "${REPO_ROOT}/blender/player.blend" ]; then
    echo "[ERROR] blender/player.blend fehlt! Bitte Google-Drive-Assets nach ${REPO_ROOT} mounten/symlinking." >&2
    exit 1
fi

if command -v nvidia-smi >/dev/null 2>&1; then
    echo "[GPU] $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | head -n 1)"
fi

START_TS="$(date +%s)"

# shellcheck disable=SC2086
"${OVERTURBO_PYTHON_EXE}" engine/scripts/batch_prerender_squad.py \
    --club "${CLUB}" \
    --player "${PLAYER}" \
    --kit-mode "${KIT_MODE}" \
    --face-mode "${FACE_MODE}" \
    --cameras "${CAMERAS}" \
    --gpu-backend "${GPU_BACKEND}" \
    --workers "${WORKERS}" \
    ${FORCE_FLAG}

END_TS="$(date +%s)"
ELAPSED=$((END_TS - START_TS))
MINS=$((ELAPSED / 60))
SECS=$((ELAPSED % 60))

echo ""
echo "========================================================================"
echo "[OverTurbo 1-Player L4 Stress-Test — ERGEBNIS]"
echo "  Club / Spieler: ${CLUB} / ${PLAYER}"
echo "  Face-Mode:      ${FACE_MODE} (assets/${ACTIONS_SUBDIR})"
echo "  Gesamtlaufzeit: ${ELAPSED}s (${MINS}m ${SECS}s)"
"${OVERTURBO_PYTHON_EXE}" - "${REPO_ROOT}" "${ACTIONS_SUBDIR}" "${CLUB}" "${PLAYER}" "${ELAPSED}" <<'PY'
import sys
from pathlib import Path

repo_root = Path(sys.argv[1])
actions_subdir = sys.argv[2]
club = sys.argv[3]
player = sys.argv[4]
elapsed = max(1, int(sys.argv[5]))

base = repo_root / "assets" / actions_subdir / club
webps = []
actions = set()
if base.is_dir():
    for kit_dir in base.iterdir():
        p_dir = kit_dir / player
        if p_dir.is_dir():
            for f in p_dir.rglob("*.webp"):
                webps.append(f)
                rel = f.relative_to(p_dir)
                if len(rel.parts) >= 2:
                    actions.add(rel.parts[0])

total_mb = sum(f.stat().st_size for f in webps) / (1024 * 1024)
fps = len(webps) / elapsed
ms_per_frame = (elapsed * 1000.0 / len(webps)) if webps else 0.0
print(f"  Actions:        {len(actions)}")
print(f"  WebP-Frames:    {len(webps)} ({total_mb:.2f} MB)")
print(f"  Durchsatz:      {fps:.2f} Frames/s ({ms_per_frame:.1f} ms/Frame eff.)")
PY
echo "========================================================================"
