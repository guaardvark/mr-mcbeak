#!/usr/bin/env bash
# ==============================================================================
# Mr. McBeak setup
# Installs dependencies into a dedicated venv, downloads every model and voice
# the listener uses (each named with its size and source before it is
# fetched), links the mcbeak command and checks for the assistant CLIs.
# Safe to run again: anything already on disk is kept.
# ==============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$SCRIPT_DIR/.venv"
MODELS_PIPER="$SCRIPT_DIR/models/piper"
# Reuse Guaardvark voice models if a checkout is present (override with GUAARDVARK_PIPER_DIR)
GUAARDVARK_PIPER_DIR="${GUAARDVARK_PIPER_DIR:-${GUAARDVARK_DIR:-$HOME/guaardvark}/backend/tools/voice/piper-models}"

echo "=========================================================================="
echo "🎙️  Setting up Mr. McBeak..."
echo "=========================================================================="

# A download tool: wget or curl, whichever is installed
fetch() {
    local url="$1" out="$2"
    if command -v wget >/dev/null 2>&1; then
        wget -q --show-progress -O "$out.part" "$url"
    elif command -v curl >/dev/null 2>&1; then
        curl -fL --progress-bar -o "$out.part" "$url"
    else
        echo "❌ Neither wget nor curl is installed; install one (sudo apt install wget) and run ./setup.sh again." >&2
        exit 1
    fi
    mv "$out.part" "$out"
}

# 1. Python 3.11 to 3.13 (requirements.txt is pinned for these; kokoro-onnx
#    0.6.1 has no build for 3.14, Ubuntu 26.04's own python3) in a dedicated venv
python_supported() {
    "$1" -c 'import sys; sys.exit(0 if (3, 11) <= sys.version_info[:2] <= (3, 13) else 1)' 2>/dev/null
}

pick_python() {
    local candidate
    if [ -n "${MCBEAK_PYTHON:-}" ]; then
        if command -v "$MCBEAK_PYTHON" >/dev/null 2>&1 && python_supported "$MCBEAK_PYTHON"; then
            echo "$MCBEAK_PYTHON"
            return 0
        fi
        echo "MCBEAK_PYTHON=$MCBEAK_PYTHON is not a Python 3.11 to 3.13." >&2
        return 1
    fi
    for candidate in python3.12 python3.13 python3.11 python3; do
        if command -v "$candidate" >/dev/null 2>&1 && python_supported "$candidate"; then
            echo "$candidate"
            return 0
        fi
    done
    return 1
}

no_python_help() {
    local found="none"
    command -v python3 >/dev/null 2>&1 && found="$(python3 --version 2>&1)"
    {
        echo "❌ Mr. McBeak needs Python 3.11, 3.12 or 3.13 (3.14 does not work: kokoro-onnx 0.6.1"
        echo "   has no build for it). This machine's python3 is: $found"
        echo ""
        echo "   Ubuntu 22.04:  sudo apt install python3.11 python3.11-venv"
        echo "   Ubuntu 26.04 or Debian:"
        echo "       sudo add-apt-repository ppa:deadsnakes/ppa"
        echo "       sudo apt install python3.12 python3.12-venv"
        echo "   Then run ./setup.sh again. To use a Python elsewhere on this machine:"
        echo "       MCBEAK_PYTHON=/path/to/python3.12 ./setup.sh"
    } >&2
}

if [ ! -x "$VENV_DIR/bin/python" ]; then
    if ! PYTHON_CMD="$(pick_python)"; then
        no_python_help
        exit 1
    fi
    echo "📦 Creating an isolated Python virtual environment at $VENV_DIR with $PYTHON_CMD ($("$PYTHON_CMD" --version 2>&1))..."
    if ! "$PYTHON_CMD" -m venv "$VENV_DIR"; then
        rm -rf "$VENV_DIR"
        echo "❌ $PYTHON_CMD cannot create a virtual environment. Debian/Ubuntu: sudo apt install ${PYTHON_CMD##*/}-venv, then run ./setup.sh again." >&2
        exit 1
    fi
elif ! python_supported "$VENV_DIR/bin/python"; then
    echo "❌ $VENV_DIR was built with $("$VENV_DIR/bin/python" --version 2>&1), which the voice packages do not install on." >&2
    echo "   Remove that folder and run ./setup.sh again; it will pick a supported Python." >&2
    exit 1
fi

echo "📦 Installing / verifying Python dependencies (pinned in requirements.txt)..."
"$VENV_DIR/bin/pip" install --quiet --disable-pip-version-check -r "$SCRIPT_DIR/requirements.txt"

# The microphone and speakers go through PortAudio, a system library pip cannot install
AUDIO_PROBLEM="$(MCBEAK_DIR="$SCRIPT_DIR" "$VENV_DIR/bin/python" -c 'import os, sys; sys.path.insert(0, os.environ["MCBEAK_DIR"]); from core import audio_device; print(audio_device.library_problem() or "")' 2>/dev/null || echo "The microphone and speakers could not be checked.")"
if [ -n "$AUDIO_PROBLEM" ]; then
    echo "⚠️  $AUDIO_PROBLEM"
    echo "   Setup carries on; everything except listening and speaking works without it."
fi

# 2. Piper voice (rhasspy/piper-voices v1.0.0, en_US-libritts-high, 137 MB, CC BY 4.0 dataset)
echo "🔊 Checking the Piper voice in $MODELS_PIPER..."
mkdir -p "$MODELS_PIPER"
if [ ! -f "$MODELS_PIPER/en_US-libritts-high.onnx" ]; then
    if [ -f "${GUAARDVARK_PIPER_DIR}/en_US-libritts-high.onnx" ]; then
        echo "   • Copying the LibriTTS voice from local Guaardvark tools..."
        cp "${GUAARDVARK_PIPER_DIR}"/en_US-libritts-high.onnx* "$MODELS_PIPER/"
    else
        echo "   • Downloading the Piper LibriTTS voice (137 MB) from huggingface.co/rhasspy/piper-voices (v1.0.0)..."
        fetch "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_US/libritts/high/en_US-libritts-high.onnx" \
            "$MODELS_PIPER/en_US-libritts-high.onnx"
    fi
fi
# The voice's config (20 kB) is kept in the repository
if [ ! -f "$MODELS_PIPER/en_US-libritts-high.onnx.json" ]; then
    fetch "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_US/libritts/high/en_US-libritts-high.onnx.json" \
        "$MODELS_PIPER/en_US-libritts-high.onnx.json"
fi

# 3. End-of-turn model (Smart Turn v3.2, pipecat-ai, BSD-2-Clause, 8.7 MB, runs on the CPU)
echo "⏱️  Checking the end-of-turn model..."
MCBEAK_DIR="$SCRIPT_DIR" "$VENV_DIR/bin/python" - <<'PY'
import os, sys
root = os.environ["MCBEAK_DIR"]
sys.path.insert(0, root)
from core.privacy import disable_telemetry
disable_telemetry()
from core import turn_detector
folder = os.path.join(root, "models", "smart-turn")
path = turn_detector.model_path(folder)
if path.exists():
    print(f"   • present: {path}")
else:
    print(f"   • Downloading Smart Turn v3.2 (8.7 MB) from huggingface.co/{turn_detector.MODEL_REPO}...", flush=True)
    print(f"   • downloaded: {turn_detector.download_model(folder)}")
PY

# 4. Kokoro voices (hexgrad/Kokoro-82M via kokoro-onnx, Apache-2.0, 326 MB + 28 MB)
MODELS_KOKORO="$SCRIPT_DIR/models/kokoro"
mkdir -p "$MODELS_KOKORO"
for f in kokoro-v1.0.onnx voices-v1.0.bin; do
    if [ ! -f "$MODELS_KOKORO/$f" ]; then
        echo "   • Downloading Kokoro $f ($([ "$f" = kokoro-v1.0.onnx ] && echo 326 MB || echo 28 MB)) from github.com/thewh1teagle/kokoro-onnx (release model-files-v1.0)..."
        fetch "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/$f" "$MODELS_KOKORO/$f"
    fi
done

# 5. Speech recognition: the Whisper models named in stt.model_size and
#    stt.name_check_model (config.yaml, then ~/.config/mcbeak/settings.yaml), at
#    pinned revisions, into the Hugging Face cache (~/.cache/huggingface/hub).
#    6. Tone-of-voice model (emotion2vec+ large, FunASR Model License 1.1, 649 MB),
#    only when emotion.enabled is true.
echo "🗣️  Checking the speech recognition models..."
MCBEAK_DIR="$SCRIPT_DIR" "$VENV_DIR/bin/python" - <<'PY'
import os, sys
root = os.environ["MCBEAK_DIR"]
sys.path.insert(0, root)
from core.privacy import disable_telemetry
disable_telemetry()
import yaml
from core import emotion, local_settings
from core.stt_engine import STTEngine, WHISPER_SIZES
config = local_settings.apply(yaml.safe_load(open(os.path.join(root, "config.yaml"))) or {})
stt = config.get("stt") or {}
for name in dict.fromkeys(n for n in (stt.get("model_size"), stt.get("name_check_model")) if n):
    size = WHISPER_SIZES.get(name, "")
    engine = STTEngine(name)
    print(f"   • Whisper {name}{f' ({size})' if size else ''}: {engine._local_model_path()}", flush=True)
if (config.get("emotion") or {}).get("enabled"):
    folder = os.path.join(root, "models", "emotion")
    path = emotion.model_path(folder)
    if not path.exists():
        print(f"   • Downloading the tone model emotion2vec+ large (649 MB) from huggingface.co/{emotion.MODEL_REPO}...", flush=True)
        path = emotion.download_model(folder)
    print(f"   • tone model: {path}")
PY

# 7. The mcbeak command, in ~/.local/bin
mkdir -p "$HOME/.local/bin"
ln -sf "$SCRIPT_DIR/run.sh" "$HOME/.local/bin/mcbeak"
case ":$PATH:" in
    *":$HOME/.local/bin:"*) ;;
    *) echo "⚠️  $HOME/.local/bin is not on your PATH, so the mcbeak command will not be found yet."
       echo "   Add it:  echo 'export PATH=\"\$HOME/.local/bin:\$PATH\"' >> ~/.bashrc  then open a new terminal."
       echo "   Until then, run $SCRIPT_DIR/run.sh in place of mcbeak." ;;
esac

# 8. Assistant CLIs: the team is the ones installed here
echo "🤖 Verifying AI Assistant CLIs..."
for cli in claude codex grok agy agent guaardvark ollama; do
    if command -v "$cli" >/dev/null 2>&1; then
        echo "   ✅ Found CLI: $cli ($(command -v $cli))"
    else
        echo "   ⚠️  CLI not found in PATH: $cli"
    fi
done
echo "   Each one found joins the team; \`mcbeak team\` lists who is missing and where to install it."

# 9. Run Verification Unit Tests
echo "🧪 Running unit tests..."
(cd "$SCRIPT_DIR" && "$VENV_DIR/bin/python" -m unittest discover -s tests -q)

echo "=========================================================================="
echo "✨ Mr. McBeak is set up."
echo "🚀 Start with:"
echo "   mcbeak --doctor      # Check audio, models, CLIs and permissions"
echo "   mcbeak               # Listen and talk"
echo "   mcbeak team          # Who is on the team; mcbeak team add NAME KIND to add someone"
echo "   mcbeak --test-voice  # Hear each team member's voice"
echo "=========================================================================="
