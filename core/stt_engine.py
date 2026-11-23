"""
Faster-Whisper Speech-to-Text (STT) Engine.
Matches Guaardvark voice handling: 16 kHz float32, peak-normalize, VAD, anti-hallucination.
"""
import os
import re
import time
import logging
import numpy as np
from typing import Tuple, Optional

logger = logging.getLogger(__name__)

try:
    from faster_whisper import WhisperModel
    from faster_whisper.utils import download_model
    FASTER_WHISPER_AVAILABLE = True
except ImportError:
    FASTER_WHISPER_AVAILABLE = False
    WhisperModel = None
    download_model = None

# Commits setup.sh downloads, so every install hears with the same model.
# large-v3-turbo's repository moved to dropbox-dash/; Hugging Face redirects.
WHISPER_REVISIONS = {
    "large-v3-turbo": "0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf",   # mobiuslabsgmbh/faster-whisper-large-v3-turbo
    "small.en": "d1d751a5f8271d482d14ca55d9e2deeebbae577f",         # Systran/faster-whisper-small.en
}
WHISPER_SIZES = {"large-v3-turbo": "1.6 GB", "small.en": "490 MB"}
# Models too slow on a CPU to answer a spoken question promptly
SLOW_ON_CPU = ("large-v3-turbo", "large-v3", "large-v2", "large-v1", "large", "medium", "medium.en",
               "distil-large-v3", "distil-large-v2")


def cuda_devices() -> int:
    """How many CUDA GPUs CTranslate2 can use (0 without a GPU or driver)."""
    try:
        import ctranslate2
        return int(ctranslate2.get_cuda_device_count())
    except Exception:
        return 0


# tiny.en / Whisper classic garbage on silence, TTS echo, and un-normalized clips
_HALLUCINATIONS = {
    "you",
    "thank you",
    "thanks",
    "thanks for watching",
    "thank you for watching",
    "thank you for watching this video",
    "bye",
    "the",
    "a",
    "uh",
    "um",
    "hmm",
    "you you",
    "thank you you",
    "subtitle",
    "subtitles by",
    "www youtube com",
}


def normalize_transcript(text: str) -> str:
    """Lowercase, strip punctuation — used for hallucination checks."""
    cleaned = re.sub(r"[^\w\s]", " ", (text or "").lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def is_whisper_hallucination(text: str) -> bool:
    """True for empty clips and known Whisper silence hallucinations like 'you'."""
    cleaned = normalize_transcript(text)
    return (not cleaned) or cleaned in _HALLUCINATIONS


def prepare_audio(audio_data: np.ndarray, target_peak: float = 0.8) -> np.ndarray:
    """
    Flatten to 1D float32 in [-1, 1] and peak-normalize.

    Guaardvark's browser path uses autoGainControl; without that, quiet BT/analog
    mics sit at RMS ~0.004 and tiny.en hallucinates 'you'.
    """
    if audio_data is None or audio_data.size == 0:
        return np.zeros(0, dtype=np.float32)

    audio = np.asarray(audio_data)
    if audio.ndim > 1:
        audio = audio[:, 0] if audio.shape[-1] <= 8 else audio.reshape(-1)

    if np.issubdtype(audio.dtype, np.integer):
        audio = audio.astype(np.float32) / 32768.0
    else:
        audio = audio.astype(np.float32)
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        if peak > 1.0:
            audio = audio / 32768.0

    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 1e-4:
        audio = audio * (target_peak / peak)
    return np.ascontiguousarray(audio, dtype=np.float32)


class STTEngine:
    """
    Manages cached Whisper models and performs fast in-memory transcription.
    """

    def __init__(
        self,
        model_size: str = "tiny.en",
        device: str = "auto",
        compute_type: str = "int8",
        beam_size: int = 5,
        vad_filter: bool = True,
        hint_words: Optional[str] = None,
        language: Optional[str] = "en",
        lead_in: Optional[str] = None,
    ):
        self.model_size = model_size
        # Multilingual models (large-v3-turbo) would otherwise spend time guessing
        # the language of every clip, and sometimes guess wrong; "auto" lets them
        self.language = None if str(language or "auto").lower() == "auto" else language
        # Names Whisper should expect ("Mr. McBeak, Claude, Grok"). Rare words like
        # wake names were heard correctly in 14 of 48 synthetic test clips without
        # hints and 40 of 48 with them, with no names invented on noise.
        self.hint_words = hint_words or None
        # The names as a lead-in sentence (Whisper's initial prompt) instead of
        # hotwords. Measured 2026-11-10 with large-v3-turbo: 39/40 spoken commands
        # routed right against 33/40 with hotwords, and 1 false wake in 200
        # LibriSpeech clips against 6 for small.en with hotwords.
        self.lead_in = lead_in or None
        self.device = device
        self.compute_type = compute_type
        self.beam_size = beam_size
        self.vad_filter = vad_filter
        self.model: Optional[WhisperModel] = None

    def _local_model_path(self) -> str:
        """Path of the model on disk, downloading it only if it was never fetched.

        Passing a size name straight to WhisperModel asks Hugging Face for the
        latest revision on every start; the cached copy needs no network.
        setup.sh fetches the pinned revisions ahead of time; a model fetched
        here is announced first, with its size.
        """
        if os.path.isdir(self.model_size):
            return self.model_size
        revision = WHISPER_REVISIONS.get(self.model_size)
        for pinned in dict.fromkeys((revision, None)):
            try:
                return download_model(self.model_size, local_files_only=True, revision=pinned)
            except Exception:
                pass
        size = WHISPER_SIZES.get(self.model_size, "")
        logger.warning(f"Downloading the Whisper model '{self.model_size}'{f' ({size})' if size else ''} from "
                       "Hugging Face, once; ./setup.sh fetches it ahead of time.")
        return download_model(self.model_size, revision=revision)

    def _open(self, model_path: str):
        """WhisperModel on the configured device, or on the CPU with one line
        saying which setting to change when the configured one cannot work."""
        try:
            model = WhisperModel(model_path, device=self.device, compute_type=self.compute_type)
            if model.model.device == "cuda":
                # The CUDA libraries are loaded on first use, not at load time:
                # without cuBLAS/cuDNN every transcription would fail
                list(model.transcribe(np.zeros(16000, dtype=np.float32), language="en", vad_filter=False,
                                      without_timestamps=True)[0])
            return model
        except Exception as err:
            if str(self.device).lower() == "cuda" and cuda_devices() == 0:
                why = (f"stt.device is {self.device} but this machine has no usable NVIDIA GPU ({err}); "
                       "speech recognition runs on the CPU. Set stt.device: cpu in your settings file.")
            elif str(self.device).lower() in ("cuda", "auto") and cuda_devices() > 0:
                why = (f"The GPU could not run Whisper ({err}); speech recognition runs on the CPU. "
                       "Install the CUDA 12 cuBLAS and cuDNN 9 libraries, or set stt.device: cpu in your settings file.")
            else:
                why = (f"stt.compute_type {self.compute_type} does not work on this machine ({err}); using int8 "
                       "on the CPU. Set stt.compute_type: int8 in your settings file.")
            logger.warning(why)
        return WhisperModel(model_path, device="cpu", compute_type="int8")

    def load_model(self):
        """Pre-warm and cache the Whisper model in memory."""
        if not FASTER_WHISPER_AVAILABLE:
            raise RuntimeError(
                "faster-whisper is not installed. Run ./setup.sh to create the virtualenv."
            )

        if self.model is not None:
            return

        logger.info(f"Loading faster-whisper model '{self.model_size}' (device={self.device}, compute={self.compute_type})...")
        t0 = time.time()
        self.model = self._open(self._local_model_path())
        if self.model.model.device == "cpu" and self.model_size in SLOW_ON_CPU:
            logger.warning(f"Whisper {self.model_size} runs on the CPU here and takes seconds per sentence; "
                           "for quicker replies set stt.model_size: small.en in your settings file "
                           "(README, \"No NVIDIA GPU\").")

        logger.info(f"Loaded faster-whisper '{self.model_size}' in {time.time() - t0:.2f}s")

    def transcribe(self, audio_data: np.ndarray, sample_rate: int = 16000) -> Tuple[str, float]:
        """
        Transcribe a 1D float32 numpy audio array.
        Returns (text, elapsed_seconds). Empty string if no real speech.
        """
        if self.model is None:
            self.load_model()

        t0 = time.time()
        audio = prepare_audio(audio_data)
        if audio.size < int(sample_rate * 0.2):
            return "", time.time() - t0

        rms = float(np.sqrt(np.mean(audio ** 2)))
        peak = float(np.max(np.abs(audio)))
        logger.info(
            f"STT clip: samples={audio.size} dur={audio.size / sample_rate:.2f}s rms={rms:.4f} peak={peak:.4f}"
        )

        kwargs = {
            "beam_size": self.beam_size,
            "best_of": 3,
            "language": self.language,
            "vad_filter": self.vad_filter,
            "temperature": 0.0,
            "condition_on_previous_text": False,
            "without_timestamps": True,
            "compression_ratio_threshold": 2.4,
            "log_prob_threshold": -1.0,
            "no_speech_threshold": 0.6,
        }
        if self.vad_filter:
            kwargs["vad_parameters"] = dict(min_silence_duration_ms=500)
        if self.lead_in:
            kwargs["initial_prompt"] = self.lead_in
        elif self.hint_words:
            kwargs["hotwords"] = self.hint_words

        segments, _info = self.model.transcribe(audio, **kwargs)
        parts = []
        for seg in segments:
            no_speech = getattr(seg, "no_speech_prob", 0.0) or 0.0
            text = (seg.text or "").strip()
            if not text:
                continue
            if no_speech > 0.6:
                logger.debug(f"Dropping high no_speech_prob={no_speech:.2f} segment: {text!r}")
                continue
            if is_whisper_hallucination(text):
                logger.info(f"Dropping Whisper hallucination: {text!r}")
                continue
            parts.append(text)

        full_text = " ".join(parts).strip()
        if is_whisper_hallucination(full_text):
            logger.info(f"Dropping Whisper hallucination: {full_text!r}")
            full_text = ""

        return full_text, time.time() - t0
