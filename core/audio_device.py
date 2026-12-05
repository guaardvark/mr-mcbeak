"""
The microphone and speakers, through sounddevice (PortAudio).

sounddevice raises OSError at import when the PortAudio library is missing, so
it is imported here once and never at the top of another module: commands that
need no audio (help, team, settings, transcript, doctor) keep working without
it. Anything that does need audio calls require_input()/require_output() first
and gets AudioUnavailable, whose message says what is missing and how to add
it.
"""
from typing import Optional

try:
    import sounddevice as sd
    IMPORT_ERROR: Optional[BaseException] = None
except Exception as err:   # OSError: PortAudio missing; ImportError: package missing;
    sd = None                # PortAudioError: PortAudio cannot start, e.g. no sound server to reach
    IMPORT_ERROR = err

INSTALL_PORTAUDIO = ("Install PortAudio (Debian/Ubuntu: sudo apt install libportaudio2; "
                     "Fedora: sudo dnf install portaudio; Arch: sudo pacman -S portaudio), then try again.")


class AudioUnavailable(RuntimeError):
    """No usable microphone or speaker; the message says what to do."""


def library_problem() -> Optional[str]:
    """Why sounddevice cannot be used at all, or None when it can."""
    if sd is not None:
        return None
    if isinstance(IMPORT_ERROR, ImportError):
        return "The sounddevice package is not installed in this Python. Run ./setup.sh."
    if not isinstance(IMPORT_ERROR, OSError):
        return (f"PortAudio, which Mr. McBeak uses for the microphone and speakers, could not start ({IMPORT_ERROR}). "
                "Check that the sound server (PipeWire or PulseAudio) is running for this user, then run mcbeak --doctor.")
    return f"The PortAudio library, which Mr. McBeak uses for the microphone and speakers, is not installed. {INSTALL_PORTAUDIO}"


def _device_problem(kind: str) -> Optional[str]:
    """Why there is no default input or output device, or None when there is one."""
    what = "microphone" if kind == "input" else "speaker or headphones"
    try:
        info = sd.query_devices(kind=kind)
    except Exception:
        info = None
    channels = (info or {}).get(f"max_{kind}_channels", 0)
    if not channels:
        return (f"No {what} found: PortAudio sees no default {kind} device. Connect one and make it the "
                f"system's default {kind} (pavucontrol or your desktop's sound settings), then run mcbeak --doctor.")
    return None


def input_problem(sample_rate: int = 16000, channels: int = 1) -> Optional[str]:
    problem = library_problem() or _device_problem("input")
    if problem:
        return problem
    try:
        sd.check_input_settings(samplerate=sample_rate, channels=channels)
    except Exception as err:
        return (f"The default microphone cannot record {channels} channel(s) at {sample_rate} Hz ({err}). "
                "Pick another default input device, then run mcbeak --doctor.")
    return None


def output_problem() -> Optional[str]:
    problem = library_problem() or _device_problem("output")
    if problem:
        return problem
    try:
        sd.check_output_settings()
    except Exception as err:
        return f"The default speaker cannot be opened ({err}). Pick another default output device, then run mcbeak --doctor."
    return None


def require_input(sample_rate: int = 16000, channels: int = 1):
    problem = input_problem(sample_rate, channels)
    if problem:
        raise AudioUnavailable(problem)


def require_output():
    problem = output_problem()
    if problem:
        raise AudioUnavailable(problem)


def module():
    """sounddevice itself, for code about to open a stream."""
    problem = library_problem()
    if problem:
        raise AudioUnavailable(problem)
    return sd
