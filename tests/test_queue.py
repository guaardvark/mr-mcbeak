"""Questions wait their turn, only an interrupt stops work (and keeps what waits), and a voice can be chosen."""
import json
import tempfile
import threading
import time
import unittest
import zipfile
from pathlib import Path
from unittest.mock import Mock

import mcbeak
from adapters.base_adapter import descendants, stop_tree
from adapters.dispatcher import AdapterDispatcher
from core import team, voices
from core.conversation import Conversation
from core.live_feed import LiveFeed
from core.state_manager import StateManager
from core.turn_context import TurnContext


def conversation():
    state, voice = StateManager(default_assistant="claude"), Mock()
    return Conversation(state, voice, Mock(), feed=LiveFeed()), state, voice


class QueueTests(unittest.TestCase):
    def test_a_question_asked_during_work_waits_and_the_work_is_not_stopped(self):
        talk, state, _ = conversation()
        order, release = [], threading.Event()
        first, second, third = TurnContext(), TurnContext(), TurnContext()
        talk.submit(first, lambda ctx: (order.append("first"), release.wait(3)), target="claude", prompt="first")
        time.sleep(0.05)
        talk.submit(second, lambda ctx: order.append(ctx.prompt), target="claude", prompt="second")
        self.assertIs(talk.add_to_waiting("claude", "and more"), second)
        self.assertIsNone(talk.add_to_waiting("grok", "not for claude"))
        talk.submit(third, lambda ctx: order.append(ctx.prompt), target="grok", prompt="for grok")
        self.assertIsNone(talk.add_to_waiting("claude", "late"))   # only the newest waiting question grows
        self.assertFalse(first.cancelled.is_set())
        self.assertTrue(state.busy)
        self.assertEqual(talk.feed.turn, first.id)
        release.set()
        talk.future.result(3)
        self.assertEqual(order, ["first", "second and more", "for grok"])
        self.assertFalse(state.busy)

    def test_interrupt_stops_the_work_and_keeps_what_waits(self):
        talk, state, _ = conversation()
        ran = []
        first, second = TurnContext(), TurnContext()
        talk.submit(first, lambda ctx: (ran.append("first"), ctx.cancelled.wait(3)), target="claude", prompt="work")
        time.sleep(0.05)
        talk.submit(second, lambda ctx: ran.append(ctx.prompt), target="claude", prompt="said during the work")
        self.assertTrue(talk.interrupt())
        talk.future.result(3)
        self.assertTrue(first.cancelled.is_set())
        self.assertFalse(second.cancelled.is_set())
        self.assertEqual(ran, ["first", "said during the work"])
        self.assertFalse(state.busy)
        self.assertEqual(talk.take_stopped(), {"claude"})
        self.assertEqual(talk.take_stopped(), set())
        self.assertFalse(talk.interrupt())

    def test_a_new_conversation_drops_what_waits(self):
        talk, state, _ = conversation()
        ran = []
        first, second = TurnContext(), TurnContext()
        talk.submit(first, lambda ctx: (ran.append("first"), ctx.cancelled.wait(3)), target="claude", prompt="work")
        time.sleep(0.05)
        talk.submit(second, lambda ctx: ran.append("second"), target="claude", prompt="waiting")
        self.assertTrue(talk.interrupt(drop_waiting=True))
        talk.executor.submit(lambda: None).result(3)
        self.assertTrue(first.cancelled.is_set() and second.cancelled.is_set())
        self.assertEqual(ran, ["first"])
        self.assertFalse(state.busy)

    def test_talking_over_a_reply_quiets_it_and_keeps_the_work(self):
        talk, state, voice = conversation()
        turn, gate = TurnContext(), threading.Event()

        def work(ctx):
            gate.wait(3)
            talk.speak("the reply", "voice", 0, ctx)
            talk.record_turn("claude", "question", "the reply", ctx)
        talk.submit(turn, work, target="claude", prompt="question")
        time.sleep(0.05)
        talk.barge_in()
        gate.set()
        talk.future.result(3)
        self.assertTrue(turn.hushed.is_set())
        self.assertFalse(turn.cancelled.is_set())
        voice.speak.assert_not_called()
        self.assertEqual(state.conversation_history[-1]["response"], "the reply")

    def test_never_mind_takes_back_the_newest_question_only(self):
        talk, state, _ = conversation()
        working, stray = TurnContext(), TurnContext()
        talk.submit(working, lambda ctx: ctx.cancelled.wait(3), target="claude", prompt="work")
        time.sleep(0.05)
        talk.submit(stray, lambda ctx: None, target="claude", prompt="words for someone else")
        state.activate_assistant("claude")
        self.assertTrue(talk.control("never mind", "claude"))
        self.assertTrue(stray.cancelled.is_set())
        self.assertFalse(working.cancelled.is_set())
        self.assertIsNone(state.active_assistant)
        self.assertTrue(talk.control("go to sleep", "claude"))
        self.assertFalse(working.cancelled.is_set())
        self.assertTrue(talk.control("stop", "claude"))
        self.assertTrue(working.cancelled.is_set())
        talk.executor.submit(lambda: None).result(3)

    def test_words_after_a_pause_restart_a_question_only_before_any_work(self):
        talk, _, _ = conversation()
        turn, now = TurnContext(), time.monotonic()
        talk.submit(turn, lambda ctx: ctx.cancelled.wait(3), target="claude", prompt="what is the weather",
                    spoken_until=now)
        time.sleep(0.05)
        self.assertIs(talk.continuation_of("claude", now + 1.0, 4.0), turn)
        self.assertIsNone(talk.continuation_of("claude", now + 9.0, 4.0))
        self.assertTrue(talk.may_restart(turn, 3.0))
        self.assertFalse(talk.may_restart(turn, 0.0))   # too long at work to know nothing was done
        turn.acted.set()                                # it started a command
        self.assertFalse(talk.may_restart(turn, 3.0))
        turn.acted.clear()
        heard = []
        talk.submit(TurnContext(), lambda ctx: heard.append(ctx.prompt), target="claude",
                    prompt=f"{turn.prompt} in Paris", replaces=turn)
        talk.future.result(3)
        self.assertTrue(turn.cancelled.is_set())
        self.assertEqual(heard, ["what is the weather in Paris"])
        self.assertEqual(talk.take_stopped(), set())    # a restart is not a stop

    def test_the_rest_of_a_name_is_not_a_question(self):
        self.assertTrue(mcbeak.rest_of_name("Claude Code", "Coat.", ["claude", "hey claude"]))
        self.assertTrue(mcbeak.rest_of_name("Claude Code", "code", ["claude"]))
        self.assertFalse(mcbeak.rest_of_name("Claude Code", "continue", ["claude"]))
        self.assertFalse(mcbeak.rest_of_name("Claude Code", "code the parser", ["claude"]))
        self.assertFalse(mcbeak.rest_of_name("Grok", "go", ["grok"]))


class StopTreeTests(unittest.TestCase):
    def test_a_command_moved_to_its_own_session_is_stopped_too(self):
        import os
        import subprocess
        parent = subprocess.Popen(["bash", "-c", "setsid sleep 300 & sleep 300"], start_new_session=True)
        time.sleep(0.5)
        started = descendants(parent.pid)
        if not started:
            parent.kill()
            self.skipTest("no /proc to read here")
        stop_tree(parent)
        time.sleep(0.3)
        self.assertEqual([pid for pid in started if os.path.exists(f"/proc/{pid}")], [])


class VoiceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "models" / "piper").mkdir(parents=True)
        (self.root / "models" / "kokoro").mkdir()
        (self.root / "models" / "kokoro" / "kokoro-v1.0.onnx").write_bytes(b"")
        with zipfile.ZipFile(self.root / "models" / "kokoro" / "voices-v1.0.bin", "w") as packed:
            for name in ("af_heart", "am_michael", "bf_emma", "jf_alpha"):
                packed.writestr(f"{name}.npy", b"")
        (self.root / "models" / "piper" / "many.onnx").write_bytes(b"")
        (self.root / "models" / "piper" / "many.onnx.json").write_text(json.dumps({"num_speakers": 12}))
        (self.root / "models" / "piper" / "no-settings.onnx").write_bytes(b"")
        self.config = {"tts": {"models_dir": "models/piper"}, "assistants": {
            "claude": {"name": "Claude Code", "target_id": "claude", "wake_words": ["claude"]}}}
        self.path = self.root / "team.yaml"

    def tearDown(self):
        self.tmp.cleanup()

    def test_only_installed_english_voices_are_offered(self):
        ids = [v["id"] for v in voices.available(self.config, self.root)]
        self.assertEqual(ids, ["kokoro:af_heart", "kokoro:am_michael", "kokoro:bf_emma", "many.onnx"])
        self.assertIsNone(voices.problem("kokoro:af_heart", 0, self.config, self.root))
        self.assertIn("not installed", voices.problem("kokoro:zz_none", 0, self.config, self.root))
        self.assertIn("speakers 0 to 11", voices.problem("many.onnx", 40, self.config, self.root))

    def test_a_member_is_given_a_voice_and_goes_back_to_automatic(self):
        team.write_team([{"name": "Claude", "kind": "claude"}, {"name": "Ada", "kind": "claude"}], self.path)
        entry = team.set_member(self.config, "Ada", path=self.path, root=self.root, voice="kokoro:af_heart")
        self.assertEqual(entry["voice"], "kokoro:af_heart")
        self.assertEqual(team.read_team(self.path)[1], {"name": "Ada", "kind": "claude", "voice": "kokoro:af_heart"})
        with self.assertRaisesRegex(team.TeamError, "not installed"):
            team.set_member(self.config, "Ada", path=self.path, root=self.root, voice="kokoro:zz_none")
        with self.assertRaisesRegex(team.TeamError, "not installed"):
            team.replace_team(self.config, [{"name": "Claude", "kind": "claude", "voice": "nope.onnx"}],
                              path=self.path, root=self.root)
        entry = team.set_member(self.config, "Ada", path=self.path, root=self.root, voice=None)
        self.assertNotIn("voice", team.read_team(self.path)[1])
        self.assertTrue(entry["voice"])

    def test_a_new_voice_keeps_the_member_and_its_conversation(self):
        team.write_team([{"name": "Claude", "kind": "claude"}, {"name": "Ada", "kind": "claude"}], self.path)
        registry = AdapterDispatcher(team.resolve(team.read_team(self.path), self.config, self.root))
        ada = registry.adapters["ada"]
        ada.session_id = "kept"
        team.set_member(self.config, "Ada", path=self.path, root=self.root, voice="kokoro:bf_emma")
        added, removed = registry.update(team.resolve(team.read_team(self.path), self.config, self.root))
        self.assertIs(registry.adapters["ada"], ada)
        self.assertEqual((ada.voice_file, ada.session_id), ("kokoro:bf_emma", "kept"))
        self.assertEqual((registry.revoiced, added, removed), (["ada"], [], []))


if __name__ == "__main__":
    unittest.main()
