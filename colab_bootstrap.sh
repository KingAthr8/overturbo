#!/usr/bin/env bash
# ==============================================================================
# OverTurbo — Google Colab (Linux / NVIDIA L4) Bootstrap Script
# ==============================================================================
# Verwendung in Colab-Zelle:
#   !bash colab_bootstrap.sh
#   # Danach in jeder Folge-Zelle (oder via colab_test_1player.sh):
#   !source /content/overturbo_colab_env.sh && ...
#
# Oder direkt in einer laufenden Bash-Shell:
#   source colab_bootstrap.sh
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${OVERTURBO_REPO_ROOT:-$SCRIPT_DIR}"
BLENDER_VERSION="5.3.0"
BLENDER_MAJOR_MINOR="5.3"
BLENDER_DIR="/content/blender"
BLENDER_BIN="${BLENDER_DIR}/blender"
BLENDER_TARBALL="/tmp/blender-${BLENDER_VERSION}-linux-x64.tar.xz"
BLENDER_CACHE="${OVERTURBO_BLENDER_CACHE:-/content/drive/MyDrive/overturbo_colab_test/cache/blender-${BLENDER_VERSION}-linux-x64.tar.xz}"
BLENDER_URL="https://download.blender.org/release/Blender${BLENDER_MAJOR_MINOR}/blender-${BLENDER_VERSION}-linux-x64.tar.xz"
ENV_FILE="/content/overturbo_colab_env.sh"
INSTALL_PHOTO_DEPS="${OVERTURBO_INSTALL_PHOTO_DEPS:-0}"

echo "========================================================================"
echo "[OverTurbo Colab Bootstrap] Repo:    ${REPO_ROOT}"
echo "[OverTurbo Colab Bootstrap] Blender: ${BLENDER_VERSION} -> ${BLENDER_DIR}"
echo "========================================================================"

# ------------------------------------------------------------------------------
# 1. Minimale Linux-Systembibliotheken fuer Headless EEVEE & Fonts sicherstellen
# ------------------------------------------------------------------------------
echo "[1/5] Pruefe Linux-Systembibliotheken (EGL/GLVND/Fonts)..."
MISSING_PKGS=()
for pkg in libxi6 libxkbcommon0 libsm6 libxrender1 libgl1 libegl1 libglvnd0 fonts-dejavu-core xz-utils; do
    if ! dpkg -s "$pkg" >/dev/null 2>&1; then
        MISSING_PKGS+=("$pkg")
    fi
done
if [ "${#MISSING_PKGS[@]}" -gt 0 ]; then
    apt-get update -qq
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends "${MISSING_PKGS[@]}"
fi

# ------------------------------------------------------------------------------
# 2. Blender 5.3.0 Linux x64 aus Drive-Cache oder Download -> /content/blender
# ------------------------------------------------------------------------------
if [ -x "${BLENDER_BIN}" ]; then
    echo "[2/5] Blender bereits unter ${BLENDER_BIN} vorhanden — ueberspringe Download."
elif [ -f "${BLENDER_CACHE}" ]; then
    echo "[2/5] Entpacke Blender ${BLENDER_VERSION} aus Drive-Cache (${BLENDER_CACHE})..."
    mkdir -p "${BLENDER_DIR}"
    tar -xf "${BLENDER_CACHE}" --strip-components=1 -C "${BLENDER_DIR}"
else
    echo "[2/5] Lade Blender ${BLENDER_VERSION} Linux x64..."
    mkdir -p "${BLENDER_DIR}"
    curl -fL --retry 3 --retry-delay 2 -o "${BLENDER_TARBALL}" "${BLENDER_URL}"
    if [ -d "/content/drive/MyDrive/overturbo_colab_test" ]; then
        mkdir -p "$(dirname "${BLENDER_CACHE}")" || true
        cp -f "${BLENDER_TARBALL}" "${BLENDER_CACHE}.tmp" && mv -f "${BLENDER_CACHE}.tmp" "${BLENDER_CACHE}" || true
        echo "      Blender-Tarball im Drive-Cache gesichert: ${BLENDER_CACHE}"
    fi
    echo "      Entpacke nach ${BLENDER_DIR}..."
    tar -xf "${BLENDER_TARBALL}" --strip-components=1 -C "${BLENDER_DIR}"
    rm -f "${BLENDER_TARBALL}"
fi

if [ ! -x "${BLENDER_BIN}" ]; then
    echo "[ERROR] Blender-Binary nicht gefunden oder nicht ausfuehrbar: ${BLENDER_BIN}" >&2
    exit 1
fi
"${BLENDER_BIN}" --version | head -n 2

# ------------------------------------------------------------------------------
# 3. NVIDIA EGL-Treiber-Fix fuer Headless-EEVEE auf Colab L4
# ------------------------------------------------------------------------------
echo "[3/5] Konfiguriere NVIDIA EGL Vendor ICD & Umgebungsvariablen..."
EGL_VENDOR_DIR="/usr/share/glvnd/egl_vendor.d"
EGL_VENDOR_JSON="${EGL_VENDOR_DIR}/10_nvidia.json"
mkdir -p "${EGL_VENDOR_DIR}"
cat <<'EOF' > "${EGL_VENDOR_JSON}"
{
    "file_format_version" : "1.0.0",
    "ICD" : {
        "library_path" : "libEGL_nvidia.so.0"
    }
}
EOF

# NVIDIA Library-Pfade auf Colab dynamisch voranstellen
NVIDIA_LIB_PATHS=""
for libdir in /usr/lib64-nvidia /usr/local/nvidia/lib64 /usr/lib/x86_64-linux-gnu; do
    if [ -d "$libdir" ]; then
        NVIDIA_LIB_PATHS="${NVIDIA_LIB_PATHS:+${NVIDIA_LIB_PATHS}:}${libdir}"
    fi
done

export LD_LIBRARY_PATH="${NVIDIA_LIB_PATHS}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export __EGL_VENDOR_LIBRARY_FILENAMES="${EGL_VENDOR_JSON}"
export OVERTURBO_BLENDER_EXE="${BLENDER_BIN}"
export OVERTURBO_PYTHON_EXE="/usr/bin/python3"

if [ -f "${REPO_ROOT}/assets/fonts/bahnschrift.ttf" ]; then
    export OVERTURBO_UI_FONT="${REPO_ROOT}/assets/fonts/bahnschrift.ttf"
elif [ -f "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" ]; then
    export OVERTURBO_UI_FONT="/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
fi

# Persistente Env-Datei fuer Folge-Zellen in Colab schreiben
cat <<EOF > "${ENV_FILE}"
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH}"
export __EGL_VENDOR_LIBRARY_FILENAMES="${__EGL_VENDOR_LIBRARY_FILENAMES}"
export OVERTURBO_BLENDER_EXE="${OVERTURBO_BLENDER_EXE}"
export OVERTURBO_PYTHON_EXE="${OVERTURBO_PYTHON_EXE}"
${OVERTURBO_UI_FONT:+export OVERTURBO_UI_FONT="${OVERTURBO_UI_FONT}"}
EOF

echo "      EGL ICD:              ${__EGL_VENDOR_LIBRARY_FILENAMES}"
echo "      OVERTURBO_BLENDER_EXE: ${OVERTURBO_BLENDER_EXE}"
echo "      OVERTURBO_PYTHON_EXE:  ${OVERTURBO_PYTHON_EXE}"
echo "      Env gespeichert in:   ${ENV_FILE}"

# ------------------------------------------------------------------------------
# 4. 2-Sekunden Blender-Python GPU-Smoke-Check (Hard-Fail bei llvmpipe!)
# ------------------------------------------------------------------------------
echo "[4/5] Starte Blender Headless EEVEE GPU-Smoke-Check (NVIDIA vs. llvmpipe)..."
"${BLENDER_BIN}" --background --factory-startup --gpu-backend opengl --python-expr "
import sys, bpy, gpu

renderer = (gpu.platform.renderer_get() or '').strip()
vendor = (gpu.platform.vendor_get() or '').strip()

# In Headless-Mode kann EGL/OpenGL erst beim ersten EEVEE-Offscreen-Render initialisiert werden
if not renderer:
    scn = bpy.context.scene
    scn.render.engine = 'BLENDER_EEVEE'
    scn.render.resolution_x = 16
    scn.render.resolution_y = 16
    scn.render.filepath = '/tmp/overturbo_gpu_smoke.png'
    bpy.ops.render.render(write_still=True)
    renderer = (gpu.platform.renderer_get() or '').strip()
    vendor = (gpu.platform.vendor_get() or '').strip()

version = (gpu.platform.version_get() or '').strip()
print(f'[GPU_SMOKE] Vendor:   {vendor}')
print(f'[GPU_SMOKE] Renderer: {renderer}')
print(f'[GPU_SMOKE] Version:  {version}')

combined = f'{vendor} {renderer}'.lower()
if 'llvmpipe' in combined or 'softpipe' in combined or 'nvidia' not in combined:
    print(f'[GPU_SMOKE][FAIL] Kein NVIDIA-Hardware-GPU-Renderer aktiv! Gefunden: vendor={vendor!r}, renderer={renderer!r}', file=sys.stderr)
    sys.exit(1)

print('[GPU_SMOKE][OK] NVIDIA Hardware-OpenGL/EGL aktiv!')
"

# ------------------------------------------------------------------------------
# 5. Python-Abhaengigkeiten, optionales MediaPipe-Modell (nur photo) & FFmpeg
# ------------------------------------------------------------------------------
echo "[5/5] Pruefe Python-Abhaengigkeiten (INSTALL_PHOTO_DEPS=${INSTALL_PHOTO_DEPS}) & FFmpeg..."
if [ "${INSTALL_PHOTO_DEPS}" = "1" ]; then
    MP_MODEL="${REPO_ROOT}/assets/models/face_landmarker.task"
    if [ ! -f "${MP_MODEL}" ]; then
        echo "      Lade MediaPipe face_landmarker.task nach ${MP_MODEL}..."
        mkdir -p "$(dirname "${MP_MODEL}")"
        curl -fL --retry 3 --retry-delay 2 -o "${MP_MODEL}" \
            "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
    fi
    REQ_FILE="${REPO_ROOT}/requirements_colab.txt"
    if [ -f "${REQ_FILE}" ]; then
        "${OVERTURBO_PYTHON_EXE}" -m pip install -q --upgrade-strategy only-if-needed -r "${REQ_FILE}"
    else
        echo "[WARN] ${REQ_FILE} nicht gefunden — ueberspringe pip install." >&2
    fi
else
    MISSING_PY=$("${OVERTURBO_PYTHON_EXE}" - <<'PY'
import importlib
reqs = [
    ("PIL", "pillow>=10.4.0"),
    ("numpy", "numpy>=1.26.0"),
    ("cv2", "opencv-python-headless>=4.10.0"),
    ("scipy", "scipy>=1.13.0"),
    ("dotenv", "python-dotenv>=1.0.0"),
    ("requests", "requests>=2.31.0"),
    ("tqdm", "tqdm>=4.66.0"),
]
missing = []
for mod, pkg in reqs:
    try:
        importlib.import_module(mod)
    except Exception:
        missing.append(pkg)
print(" ".join(missing))
PY
)
    if [ -n "${MISSING_PY}" ]; then
        echo "      Installiere fehlende Core-Pakete: ${MISSING_PY}"
        "${OVERTURBO_PYTHON_EXE}" -m pip install -q --upgrade-strategy only-if-needed ${MISSING_PY}
    else
        echo "      Core-Python-Pakete bereits vorhanden — ueberspringe pip install."
    fi
fi

if ! command -v ffmpeg >/dev/null 2>&1; then
    echo "[ERROR] ffmpeg nicht gefunden!" >&2
    exit 1
fi
ffmpeg -version | head -n 1

if ffmpeg -hide_banner -encoders 2>/dev/null | grep -qw "h264_nvenc"; then
    echo "[FFMPEG][OK] h264_nvenc Hardware-Encoder verfuegbar!"
else
    echo "[FFMPEG][WARN] h264_nvenc nicht in ffmpeg-Encodern gefunden (Software-Fallback libx264 bleibt aktiv)."
fi

echo "========================================================================"
echo "[OverTurbo Colab Bootstrap] BEREIT! Fuer Folge-Zellen: source ${ENV_FILE}"
echo "========================================================================"
