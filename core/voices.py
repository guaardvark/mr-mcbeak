"""The voices installed on this machine: what a team member can be given.

A Kokoro voice is a name inside one model file ("kokoro:af_heart"); a Piper
voice is a model file with one or more numbered speakers
("en_US-libritts-high.onnx", speaker 430). Only what is on disk is listed.
"""
import io
import json
import os
import wave
import zipfile
from pathlib import Path
from typing import List, Optional

from core import kokoro_voice

# Kokoro's voice names start with the accent and the speaker's sex. Only its
# English voices are offered: the others are read with English pronunciation here.
KOKORO_GROUPS = {"af": "American, female", "am": "American, male", "bf": "British, female", "bm": "British, male"}


def _root(root: Optional[Path]) -> Path:
    return Path(root) if root else Path(__file__).resolve().parent.parent


def _piper_dirs(config: dict, root: Path) -> List[Path]:
    tts = config.get("tts") or {}
    main = Path(os.path.expanduser(tts.get("models_dir", "models/piper")))
    dirs = [main if main.is_absolute() else root / main]
    return dirs + [Path(os.path.expanduser(d)) for d in (tts.get("extra_model_dirs") or [])]


def _kokoro_dir(config: dict, root: Path) -> Path:
    return _piper_dirs(config, root)[0].parent / "kokoro"


def available(config: dict, root: Optional[Path] = None) -> List[dict]:
    """Every voice that can be chosen, as {"id", "label", "group", "speakers"}."""
    root = _root(root)
    found = []
    kokoro = _kokoro_dir(config, root)
    if (kokoro / kokoro_voice.MODEL_FILE).exists() and (kokoro / kokoro_voice.VOICES_FILE).exists():
        try:
            with zipfile.ZipFile(kokoro / kokoro_voice.VOICES_FILE) as packed:
                names = sorted(n[:-4] for n in packed.namelist() if n.endswith(".npy"))
        except (OSError, zipfile.BadZipFile):
            names = []
        for name in names:
            group = KOKORO_GROUPS.get(name[:2])
            if group and name[2:3] == "_":
                found.append({"id": kokoro_voice.PREFIX + name, "label": name[3:].capitalize(), "group": group,
                              "speakers": 1})
    seen = set()
    for folder in _piper_dirs(config, root):
        for model in sorted(folder.glob("*.onnx")) if folder.is_dir() else []:
            sidecar = model.with_name(model.name + ".json")
            if model.name in seen or not sidecar.exists():
                continue
            seen.add(model.name)
            try:
                speakers = int(json.loads(sidecar.read_text(encoding="utf-8")).get("num_speakers") or 1)
            except (OSError, ValueError):
                speakers = 1
            found.append({"id": model.name, "label": model.name[:-5], "group": "Piper", "speakers": max(1, speakers)})
    return found


def problem(voice, speaker, config: dict, root: Optional[Path] = None) -> Optional[str]:
    """Why this voice cannot be used here, or None when it can."""
    if not isinstance(voice, str) or not voice.strip():
        return "the voice must be the name of an installed voice"
    match = next((v for v in available(config, root) if v["id"] == voice), None)
    if match is None:
        return f'the voice "{voice}" is not installed here (mcbeak team voice lists the ones that are)'
    try:
        number = int(speaker or 0)
    except (TypeError, ValueError):
        return "voice_speaker must be a number"
    if not 0 <= number < match["speakers"]:
        return f'{voice} has speakers 0 to {match["speakers"] - 1}, not {number}'
    return None


def sample(voice: str, speaker: int, text: str, config: dict, root: Optional[Path] = None) -> bytes:
    """`text` spoken in a voice, as a WAV file. Raises ValueError when the
    voice cannot be used."""
    import numpy as np
    from core.tts_engine import SynthesisConfig, TTSEngine
    root = _root(root)
    reason = problem(voice, speaker, config, root)
    if reason:
        raise ValueError(reason[0].upper() + reason[1:] + ".")
    tts = config.get("tts") or {}
    engine = TTSEngine(models_dir=str(_piper_dirs(config, root)[0]), extra_model_dirs=tts.get("extra_model_dirs") or [])
    loaded = engine.get_or_load_voice(voice)
    rate = float(tts.get("playback_speed", 1.0)) or 1.0
    setup = SynthesisConfig(speaker_id=int(speaker or 0), length_scale=1.0 / max(rate, 0.25)) if SynthesisConfig else None
    pieces, sample_rate = [], None
    for chunk in loaded.synthesize(text, setup):
        pieces.append(chunk.audio_float_array)
        sample_rate = chunk.sample_rate
    if not pieces:
        raise ValueError("The voice produced no sound.")
    audio = np.clip(np.concatenate(pieces), -1.0, 1.0)
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(int(sample_rate))
        wav.writeframes((audio * 32767).astype("<i2").tobytes())
    return out.getvalue()
