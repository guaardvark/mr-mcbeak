"""Read-only startup diagnostics; never submit assistant prompts."""
import os
from pathlib import Path
import shutil
import subprocess


def validate_config(config):
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a mapping")
    if config.get("audio", {}).get("sample_rate", 16000) != 16000:
        raise ValueError("Set audio.sample_rate to 16000; resampling is not supported")
    assistants = config.get("assistants", {})
    if not assistants:
        raise ValueError("Configure at least one assistant")
    aliases = {a.get("target_id", key) for key, a in assistants.items()} | set(assistants)
    if config.get("system", {}).get("default_assistant", "claude") not in aliases:
        raise ValueError("system.default_assistant must name a configured assistant")
    for key, cfg in assistants.items():
        if cfg.get("permissions", "readonly") not in {"readonly", "full"}:
            raise ValueError(f"{key}: permissions must be readonly or full")
        if int(cfg.get("timeout_seconds", 120)) <= 0:
            raise ValueError(f"{key}: timeout_seconds must be positive")
    council = config.get("council", {})
    if council.get("reply_order", "completion") not in {"completion", "member"}:
        raise ValueError("council.reply_order must be completion or member")
    if any(m not in aliases for m in council.get("members", [])):
        raise ValueError("council.members contains an unknown assistant")


def doctor(config):
    failures = []

    def check(label, action):
        try:
            detail = action()
            print(f"OK {label}: {detail or 'available'}")
        except Exception as err:
            failures.append(label)
            print(f"FAIL {label}: {err}")

    check("configuration", lambda: validate_config(config))
    if "configuration" in failures:
        return 1
    from adapters.dispatcher import AdapterDispatcher
    from core.tts_engine import TTSEngine
    from core.stt_engine import FASTER_WHISPER_AVAILABLE
    from core import audio_device
    if not FASTER_WHISPER_AVAILABLE:
        failures.append("faster-whisper")
        print("FAIL faster-whisper: run ./setup.sh to install requirements")

    def audio():
        problem = (audio_device.input_problem(16000, config.get("audio", {}).get("channels", 1))
                   or audio_device.output_problem())
        if problem:
            raise ValueError(problem)
        return f"{len(audio_device.sd.query_devices())} devices; default input supports 16 kHz"
    check("audio devices", audio)

    def turn_model():
        from core import turn_detector
        if not config.get("audio", {}).get("turn_detection", True):
            return "off (audio.turn_detection); pauses are timed only"
        path = turn_detector.model_path(Path(__file__).resolve().parent.parent / "models" / "smart-turn")
        if not path.exists():
            raise ValueError(f"missing {path}; run ./setup.sh")
        turn_detector.TurnDetector(path)
        return path.name
    check("end-of-turn model", turn_model)

    def tone_model():
        from core import emotion
        if not (config.get("emotion") or {}).get("enabled"):
            return "off (emotion.enabled)"
        path = emotion.model_path(Path(__file__).resolve().parent.parent / "models" / "emotion")
        if not path.exists():
            raise ValueError(f"missing {path}; run ./setup.sh")
        return path.name
    check("tone-of-voice model", tone_model)
    tts_cfg = config.get("tts", {})
    tts = TTSEngine(models_dir=tts_cfg.get("models_dir", "models/piper"),
                    extra_model_dirs=tts_cfg.get("extra_model_dirs", []))
    dispatcher = AdapterDispatcher(config["assistants"])
    for adapter in dict.fromkeys(dispatcher.adapters.values()):
        def workspace(a=adapter):
            path = a.workspace or os.getcwd()
            if not Path(path).is_dir():
                raise ValueError(f"workspace does not exist: {path}")
            return path
        check(f"{adapter.name} workspace", workspace)

        def binary(a=adapter):
            if not getattr(a, "cli_binary", None):
                reason = a.unavailable()
                if reason:
                    raise ValueError(reason)
                return f"{a.model} at {a.host}"
            if not shutil.which(a.cli_binary):
                raise ValueError(f"install CLI {a.cli_binary} or set cli_cmd")
            result = subprocess.run([a.cli_binary, "--help"], capture_output=True, text=True, timeout=10)
            if result.returncode:
                raise ValueError("CLI --help failed; verify installation")
            if a.readonly:
                if not a.capabilities["readonly"]:
                    raise ValueError("read-only enforcement unavailable; adapter will refuse requests")
                flag = {"claude": "--permission-mode", "grok": "--deny", "cursor": "--mode",
                        "antigravity": "--mode", "codex": "--sandbox"}[a.target_id]
                if flag not in result.stdout + result.stderr:
                    raise ValueError(f"CLI help does not advertise required permission flag {flag}")
            return a.cli_binary
        check(f"{adapter.name} CLI and permissions", binary)
        def voice(a=adapter):
            loaded = tts.get_or_load_voice(a.voice_file)
            if not 0 <= a.voice_speaker < loaded.config.num_speakers:
                raise ValueError(f"invalid voice_speaker {a.voice_speaker}")
            return a.voice_file
        check(f"{adapter.name} voice", voice)
    return int(bool(failures))
