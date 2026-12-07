#!/usr/bin/env bash
# ==============================================================================
# OverTurbo — Google Colab L4 1-Spieler Haertetest (8-Way Batch Pre-Render)
# ==============================================================================
# Verwendung:
#   bash colab_test_1player.sh                         # Default: werder_bremen / friedl / home_plus_gk
#   bash colab_test_1player.sh bayern_muenchen kane    # Beliebiger Club & Spieler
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

CLUB="${1:-werder_bremen}"
PLAYER="${2:-friedl}"
KIT_MODE="${3:-home_plus_gk}"
WORKERS="${WORKERS:-4}"
GPU_BACKEND="${GPU_BACKEND:-opengl}"
CAMERAS="${CAMERAS:-8way}"
FORCE_FLAG="${FORCE_FLAG:---force}"

cd "${REPO_ROOT}"

echo "========================================================================"
echo "[OverTurbo 1-Player L4 Stress-Test]"
echo "  Repo:        ${REPO_ROOT}"
echo "  Club:        ${CLUB}"
echo "  Player:      ${PLAYER}"
echo "  Kit-Mode:    ${KIT_MODE}"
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
echo "  Gesamtlaufzeit: ${ELAPSED}s (${MINS}m ${SECS}s)"
"${OVERTURBO_PYTHON_EXE}" - "${REPO_ROOT}" "${CLUB}" "${PLAYER}" "${ELAPSED}" <<'PY'
import sys
from pathlib import Path

repo_root = Path(sys.argv[1])
club = sys.argv[2]
player = sys.argv[3]
elapsed = max(1, int(sys.argv[4]))

base = repo_root / "assets" / "actions" / club
webps = []
actions = set()
if base.is_dir():
    for kit_dir in base.iterdir():
        p_dir = kit_dir / player
        if p_dir.is_dir():
            for f in p_dir.rglob("*.webp"):
                webps.append(f)
                # assets/actions/<club>/<kit>/<player>/<action>/<cam>/0001.webp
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
