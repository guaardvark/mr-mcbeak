"""A machine like a stranger's: no microphone, no speakers, no GPU and none of
the assistant programs. Every command that needs no audio has to work, and
everything else has to say in one plain message what is missing."""
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from adapters.base_adapter import BaseAdapter
from adapters.grok_adapter import GrokAdapter
from adapters.guaardvark_adapter import GuaardvarkAdapter
from core import audio_device, team

ASSISTANT_PROGRAMS = ("claude", "codex", "grok", "agy", "agent", "cursor-agent", "guaardvark")
SAVED_LOG = textwrap.dedent("""\
    2026-01-31 21:00:00 [INFO] Starting Mr. McBeak...
    2026-01-31 21:00:00 [INFO] Registered assistant adapter: Claude Code (claude)
    2026-01-31 21:00:10 [INFO] STT clip: samples=29600 dur=1.85s rms=0.0868 peak=0.8000
    2026-01-31 21:00:10 [INFO] 🎙️  Heard (0.30s): "Claude, what is two plus two?"
    2026-01-31 21:00:10 [INFO] 🎯 Matched Target: [CLAUDE] (Similarity: 1.00)
    2026-01-31 21:00:12 [INFO] Speaking (claude): 'It is four.'
""")


def free_port() -> int:
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class StrangerMachine(unittest.TestCase):
    """Runs mcbeak.py as a user would, with a home folder of its own and a PATH
    that holds none of the assistant programs."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name)
        self.bin = self.home / "bin"
        self.bin.mkdir()
        system_path = [d for d in os.environ.get("PATH", "/usr/bin:/bin").split(os.pathsep)
                       if d and not any((Path(d) / p).exists() for p in ASSISTANT_PROGRAMS)]
        self.env = {k: v for k, v in os.environ.items() if not k.startswith("MCBEAK_")}
        self.env.update(HOME=str(self.home), XDG_CONFIG_HOME=str(self.home / ".config"),
                        XDG_STATE_HOME=str(self.home / ".state"), XDG_RUNTIME_DIR=str(self.home / ".run"),
                        PATH=os.pathsep.join([str(self.bin)] + system_path))

    def tearDown(self):
        self.tmp.cleanup()

    def mcbeak(self, *args, timeout=120):
        return subprocess.run([sys.executable, str(PROJECT_ROOT / "mcbeak.py"), *args], env=self.env,
                              cwd=str(self.home), capture_output=True, text=True, timeout=timeout)

    def assertPlain(self, result):
        self.assertNotIn("Traceback", result.stdout + result.stderr)

    def test_help(self):
        result = self.mcbeak("--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--doctor", result.stdout)
        self.assertIn("mcbeak settings", result.stdout)

    def test_team_listing_names_each_missing_program_and_where_to_get_it(self):
        result = self.mcbeak("team")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertPlain(result)
        self.assertIn("the grok command is not installed (install: Grok Build, https://docs.x.ai/build/overview)",
                      result.stdout)
        self.assertIn("the claude command is not installed", result.stdout)

    def test_settings_shows_the_file_and_the_speech_settings(self):
        settings = self.home / ".config" / "mcbeak" / "settings.yaml"
        settings.parent.mkdir(parents=True)
        settings.write_text("stt:\n  device: cpu\n  model_size: small.en\n", encoding="utf-8")
        result = self.mcbeak("settings")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(str(settings), result.stdout)
        self.assertIn("stt.device: cpu", result.stdout)
        self.assertIn("stt.model_size: small.en", result.stdout)

    def test_settings_refuses_a_broken_file_in_one_sentence(self):
        settings = self.home / ".config" / "mcbeak" / "settings.yaml"
        settings.parent.mkdir(parents=True)
        settings.write_text("stt: [unclosed\n", encoding="utf-8")
        result = self.mcbeak("settings")
        self.assertEqual(result.returncode, 1)
        self.assertPlain(result)
        self.assertIn("is not valid YAML", result.stderr)

    def test_transcript_export_from_a_saved_log(self):
        log = self.home / ".state" / "mcbeak" / "mcbeak.log"
        log.parent.mkdir(parents=True)
        log.write_text(SAVED_LOG, encoding="utf-8")
        result = self.mcbeak("transcript")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("**21:00:10 You** (to Claude Code): Claude, what is two plus two?", result.stdout)
        out = self.home / "captions.srt"
        result = self.mcbeak("transcript", "--format", "srt", "--out", str(out))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("00:00:10,000 -->", out.read_text(encoding="utf-8"))

    def test_transcript_export_from_a_real_cpu_session(self):
        # tests/fixtures/cpu_listener_log.txt is the log of a real listener run on a
        # machine with no GPU: small.en on the CPU, spoken commands fed through
        # an ALSA capture device, Grok played by a stand-in program
        log = self.home / ".state" / "mcbeak" / "mcbeak.log"
        log.parent.mkdir(parents=True)
        log.write_text((PROJECT_ROOT / "tests" / "fixtures" / "cpu_listener_log.txt").read_text(encoding="utf-8"),
                       encoding="utf-8")
        result = self.mcbeak("transcript", "--format", "txt")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("You (to Grok): Hey Grok, what is the order?", result.stdout)
        self.assertIn("You (to Team): Hey team, everybody ready?", result.stdout)
        self.assertIn("Grok: A decorator wraps a function to add behaviour.", result.stdout)

    def test_transcript_without_a_log_says_so(self):
        result = self.mcbeak("transcript")
        self.assertEqual(result.returncode, 1)
        self.assertIn("No sessions in", result.stderr)

    def test_commands_that_need_audio_stop_with_one_plain_message(self):
        probe = subprocess.run([sys.executable, "-c", "from core import audio_device as a; "
                                "print(a.output_problem() is None and a.input_problem() is None)"],
                               env=self.env, cwd=str(PROJECT_ROOT), capture_output=True, text=True)
        if probe.stdout.strip() == "True":
            self.skipTest("this machine has a microphone and a speaker")
        for args in (["--test-voice"], ["--mic-check"], ["--listen"], []):
            result = self.mcbeak(*args)
            self.assertEqual(result.returncode, 1, args)
            self.assertPlain(result)
            self.assertRegex(result.stderr, r"PortAudio|No speaker|No microphone")
            self.assertIn("Commands that need no audio still work", result.stderr)

    def test_doctor_reports_audio_and_missing_programs_without_a_traceback(self):
        result = self.mcbeak("--doctor")
        self.assertPlain(result)
        self.assertIn("audio devices:", result.stdout)
        self.assertIn("Guaardvark", result.stdout)

    def test_asking_an_absent_member_says_what_to_install(self):
        result = self.mcbeak("--cli", "grok", "hello")
        self.assertEqual(result.returncode, 1)
        self.assertPlain(result)
        self.assertIn("Grok is not on the team here: the grok command is not installed", result.stderr)

    def test_the_rest_of_the_team_answers_when_one_member_is_absent(self):
        # A stand-in for the grok program, not a recording of the real one: it
        # prints the JSON shape GrokAdapter reads ({"text", "sessionId"}). Claude,
        # Codex, Antigravity, Cursor and Guaardvark stay absent.
        grok = self.bin / "grok"
        grok.write_text('#!/bin/sh\necho \'{"text": "Ready.", "sessionId": "s1"}\'\n', encoding="utf-8")
        grok.chmod(0o755)
        settings = self.home / ".config" / "mcbeak" / "settings.yaml"
        settings.parent.mkdir(parents=True)
        settings.write_text(f'assistants:\n  guaardvark:\n    api_url: "http://127.0.0.1:{free_port()}/api"\n',
                            encoding="utf-8")
        result = self.mcbeak("--cli", "team", "are you there")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertPlain(result)
        self.assertIn("Grok: Ready.", result.stdout)
        self.assertIn("Claude Code is not on the team here", result.stdout)


class SpeechOnTheCpu(unittest.TestCase):
    """Speech in, routed name out, on the CPU with the models setup.sh fetched.
    Skipped where they are not on disk (CI does not download 600 MB)."""

    def test_piper_speech_is_heard_and_routed_on_the_cpu(self):
        from core.stt_engine import STTEngine, WHISPER_REVISIONS
        from faster_whisper.utils import download_model
        voice_file = PROJECT_ROOT / "models" / "piper" / "en_US-libritts-high.onnx"
        try:
            download_model("small.en", local_files_only=True, revision=WHISPER_REVISIONS["small.en"])
        except Exception:
            self.skipTest("small.en is not on disk; ./setup.sh fetches it")
        if not voice_file.exists():
            self.skipTest("the Piper voice is not on disk; ./setup.sh fetches it")
        import numpy as np
        from piper import PiperVoice, SynthesisConfig
        import mcbeak
        voice = PiperVoice.load(str(voice_file))
        # Noise off, so the same audio comes out every run
        chunks = list(voice.synthesize("Hey team, everybody ready?", syn_config=SynthesisConfig(
            speaker_id=430, noise_scale=0.0, noise_w_scale=0.0)))
        audio = np.concatenate([c.audio_float_array for c in chunks])
        at = np.arange(0, len(audio), chunks[0].sample_rate / 16000.0)
        audio = np.interp(at, np.arange(len(audio)), audio).astype(np.float32)
        config = mcbeak.load_config()
        stt = STTEngine("small.en", device="cpu", compute_type="int8", lead_in=mcbeak.whisper_lead_in(config))
        stt.load_model()
        self.assertEqual(stt.model.model.device, "cpu")
        text, _ = stt.transcribe(audio)
        self.assertEqual(mcbeak.Roster(config).matcher.match(text).target, "team", text)


class AudioMessages(unittest.TestCase):
    def test_missing_portaudio_names_the_package_to_install(self):
        with patch.object(audio_device, "sd", None), \
                patch.object(audio_device, "IMPORT_ERROR", OSError("PortAudio library not found")):
            problem = audio_device.output_problem()
            self.assertIn("sudo apt install libportaudio2", problem)
            with self.assertRaises(audio_device.AudioUnavailable):
                audio_device.module()

    def test_missing_sounddevice_package_points_at_setup(self):
        with patch.object(audio_device, "sd", None), \
                patch.object(audio_device, "IMPORT_ERROR", ImportError("No module named 'sounddevice'")):
            self.assertIn("./setup.sh", audio_device.input_problem())


class AbsentMembers(unittest.TestCase):
    def test_note_for_a_missing_program_says_where_to_get_it(self):
        cfg = team.apply({"assistants": {"grok": {"name": "Grok", "cli_cmd": "no-such-grok-here"},
                                         "guaardvark": {"name": "Guaardvark"}}},
                         path=Path(tempfile.gettempdir()) / "no-such-team-file.yaml")
        self.assertEqual(list(cfg["assistants"]), ["guaardvark"])
        self.assertIn("https://docs.x.ai/build/overview", cfg["team_notes"][0])

    def test_a_program_gone_since_start_gives_a_plain_reply(self):
        adapter = GrokAdapter({"cli_cmd": "/nonexistent/grok"})
        reply = adapter.execute("hello")
        self.assertEqual(reply, "Grok cannot answer: the grok command is not installed.")
        self.assertEqual(adapter.last_error, "the grok command is not installed")

    def test_guaardvark_sits_out_when_neither_its_server_nor_its_command_is_there(self):
        adapter = GuaardvarkAdapter({"cli_cmd": "/nonexistent/guaardvark", "permissions": "full",
                                     "api_url": f"http://127.0.0.1:{free_port()}/api/enhanced-chat"})
        self.assertIn("is not installed", adapter.unavailable())
        self.assertIn("cannot answer", adapter.execute("hello"))
        self.assertIsNotNone(adapter.last_error)

    def test_guaardvark_is_available_when_its_server_listens(self):
        import socket
        with socket.socket() as server:
            server.bind(("127.0.0.1", 0))
            server.listen(1)
            port = server.getsockname()[1]
            adapter = GuaardvarkAdapter({"cli_cmd": "/nonexistent/guaardvark",
                                         "api_url": f"http://127.0.0.1:{port}/api/enhanced-chat"})
            self.assertIsNone(adapter.unavailable())


if __name__ == "__main__":
    unittest.main()
