#!/usr/bin/env bash
# Build XrigHarness.AppImage for Linux x86_64.
#
# Strategy: stage a relocatable CPython + the project's venv into an AppDir,
# bundle the llama-server binary (+ its ggml .so siblings), then pack with
# appimagetool. The 6.7GB GGUF model is NOT bundled — it downloads on first run
# (or the user points XRIG_LLAMA__MODEL_FILE at their own).
#
# Prereqs: uv, wget, and appimagetool (auto-fetched below).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APPDIR="${ROOT}/build/XrigHarness.AppDir"
LLAMA_SRC="${LLAMA_SRC:-${HOME}/.xrig-harness/bin}"   # where llama-server + .so live
PYVER="${PYVER:-3.12}"

echo ">> clean AppDir"
rm -rf "${APPDIR}"
mkdir -p "${APPDIR}/usr/bin" "${APPDIR}/usr/lib" "${APPDIR}/usr/llama"

echo ">> stage a relocatable CPython ${PYVER} via uv"
# uv can install a standalone, relocatable CPython we can copy wholesale.
uv python install "${PYVER}"
PYHOME="$(uv python find "${PYVER}")"
cp -a "$(dirname "$(dirname "${PYHOME}")")/." "${APPDIR}/usr/"
# The standalone CPython is flagged PEP-668 externally-managed; since we *own*
# this bundled interpreter, drop the marker so pip can install into it.
rm -f "${APPDIR}"/usr/lib/python*/EXTERNALLY-MANAGED

echo ">> install the app + memory + channels into the bundled interpreter"
"${APPDIR}/usr/bin/python3" -m ensurepip --upgrade 2>/dev/null || true
"${APPDIR}/usr/bin/python3" -m pip install --break-system-packages \
    --no-warn-script-location "${ROOT}[memory,channels]"

echo ">> bundle llama-server + ggml backends"
if [ -d "${LLAMA_SRC}" ]; then
    cp -a "${LLAMA_SRC}/." "${APPDIR}/usr/llama/"
else
    echo "!! ${LLAMA_SRC} not found — AppImage will need XRIG_LLAMA__SERVER_BINARY at runtime"
fi

echo ">> AppRun + desktop + icon"
install -m 0755 "${ROOT}/packaging/AppRun" "${APPDIR}/AppRun"
install -m 0644 "${ROOT}/packaging/xrig-harness.desktop" "${APPDIR}/xrig-harness.desktop"
# Minimal placeholder icon (replace with a real one).
: > "${APPDIR}/xrig-harness.png"

echo ">> fetch appimagetool if missing"
TOOL="${ROOT}/build/appimagetool-x86_64.AppImage"
if [ ! -x "${TOOL}" ]; then
    wget -qO "${TOOL}" \
      "https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-x86_64.AppImage"
    chmod +x "${TOOL}"
fi

echo ">> pack"
ARCH=x86_64 "${TOOL}" "${APPDIR}" "${ROOT}/build/XrigHarness-x86_64.AppImage"
echo ">> done: ${ROOT}/build/XrigHarness-x86_64.AppImage"
