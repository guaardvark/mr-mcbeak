"""Serialize backend turns while keeping transcription and local controls responsive."""
from concurrent.futures import ThreadPoolExecutor
import threading
import time
from core.turn_context import TurnContext


class Conversation:
    def __init__(self, state, tts, dispatcher, feed=None):
        self.state, self.tts, self.dispatcher = state, tts, dispatcher
        # Optional core.live_feed.LiveFeed: who is thinking and speaking, for a screen
        self.feed = feed
        self.on_cancel = None
        self.on_reset = None
        self.context = None
        self.future = None
        self.last_reply = None
        # (target, prompt, context) of the turn still waiting for its reply, so
        # words added while an assistant is thinking join that question instead
        # of cancelling it
        self.pending = None
        # The last question sent: (target, prompt, context, time of its last word)
        self.last_sent = None
        # The core.project.Project the team is working on, while it runs
        self.job = None
        self.lock = threading.RLock()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="turn")

    def cancel(self, replaced: bool = False):
        """Stop the turn under way. `replaced` when a new turn is taking its
        place, which the live feed shows as the new question, not an interruption."""
        with self.lock:
            if self.context:
                self.context.cancel()
            if self.future:
                self.future.cancel()
            if self.on_cancel:
                self.on_cancel()
            self.tts.stop()
            self.state.finish_turn()
            if self.feed and self.feed.interrupt() and not replaced:
                self.feed.emit("interrupted")

    def barge_in(self):
        """The user started talking over a reply. An ordinary turn stops. A job
        the team is working on goes quiet and carries on: minutes of work are
        not thrown away because someone spoke, and "stop" still ends it."""
        job = self.working_job()
        if job is None:
            self.cancel()
            return
        job.hush()
        self.tts.stop()

    def working_job(self):
        """The job the team is still working on. None once its result is in,
        though the lead may still be saying it: from then on what the user
        says is a new turn, not an addition to the job."""
        job = self.job
        return job if job is not None and not job.board.finished else None

    def submit(self, context, work, target=None, prompt=None, spoken_until=None):
        with self.lock:
            self.cancel(replaced=True)
            self.context = context
            self.pending = (target, prompt, context) if prompt else None
            if prompt:
                self.last_sent = (target, prompt, context, spoken_until or time.monotonic())
            self.state.begin_turn()
            if self.feed:
                self.feed.begin(context.id)

            def run():
                try:
                    if not context.cancelled.is_set():
                        work(context)
                finally:
                    with self.lock:
                        if self.context is context:
                            self.state.finish_turn()
                        self._answered(context)
                    if self.feed:
                        self.feed.end(context.id)
            self.future = self.executor.submit(run)

    def unanswered(self, target):
        """The prompt of the turn to `target` still waiting for its reply, or None."""
        with self.lock:
            if self.pending and self.pending[0] == target and not self.pending[2].cancelled.is_set():
                return self.pending[1]
            return None

    def continuation_of(self, target, started_at, window):
        """The last question to `target` if speech starting at `started_at` carries it on:
        it began within `window` seconds of that question's last word and before the
        reply had been spoken in full. A natural pause longer than the end-of-speech
        silence otherwise splits one sentence into two turns, and with fast replies
        the first half is answered before the rest is said."""
        with self.lock:
            if not self.last_sent or started_at is None:
                return None
            sent_target, prompt, context, spoken_until = self.last_sent
            if sent_target != target or not 0 <= started_at - spoken_until <= window:
                return None
            finished = getattr(context, "reply_finished_at", None)
            if finished is not None and finished <= started_at:
                return None
            return prompt

    def _answered(self, context):
        if self.pending and self.pending[2] is context:
            self.pending = None

    def record_turn(self, member, prompt, reply, context):
        with self.lock:
            if context.cancelled.is_set():
                return False
            self._answered(context)
            self.state.record_turn(member, prompt, reply)
            return True

    def _shown(self, who, context):
        """Keyword arguments that show `who` speaking on the live feed, sentence by sentence."""
        if not (self.feed and who):
            return {}
        self.feed.speaking(context.id, who)
        return {"on_sentence": lambda sentence: self.feed.speaking(context.id, who, sentence)}

    def speak(self, text, voice, speaker, context, who=None):
        """`who` is the member key whose reply this is, for the live feed."""
        with self.lock:
            if context.cancelled.is_set():
                return
            self.last_reply = (text, voice, speaker)
        self.tts.speak(text, voice_file=voice, speaker_id=speaker, context=context, **self._shown(who, context))
        if self.feed and who:
            self.feed.idle(context.id, who)
        if not context.cancelled.is_set():
            context.reply_finished_at = time.monotonic()

    def speak_stream(self, feed, voice, speaker, context, who=None):
        """Speak sentences from a SentenceFeed as they arrive."""
        if context.cancelled.is_set():
            return
        self.tts.speak("", voice_file=voice, speaker_id=speaker, context=context,
                       sentences=feed.sentences(context), **self._shown(who, context))
        if self.feed and who:
            self.feed.idle(context.id, who)
        with self.lock:
            self.last_reply = (feed.spoken, voice, speaker)
        if not context.cancelled.is_set():
            context.reply_finished_at = time.monotonic()

    # What people actually say for each control, after "please", "okay" and
    # the like are dropped from either end
    CONTROLS = {
        "stop": ("stop", "stop it", "stop talking", "be quiet", "quiet", "that's enough", "enough", "shush",
                 "shut up"),
        # Also what people say when the follow-up window caught words meant for
        # someone else in the room or on the phone
        "go to sleep": ("go to sleep", "sleep", "go back to sleep", "stop listening", "not you",
                        "not talking to you", "i'm not talking to you", "i wasn't talking to you",
                        "wasn't talking to you", "never mind", "nevermind", "forget it"),
        "new conversation": ("new conversation", "start a new conversation", "start over", "fresh start",
                             "forget this conversation"),
        "repeat that": ("repeat that", "repeat", "say that again", "say it again", "come again",
                        "what did you say", "can you repeat that", "could you repeat that"),
    }
    _FILLER = ("please", "okay", "ok", "now", "thanks", "thank you", "just", "hey", "yeah", "no", "sorry", "oh")

    @classmethod
    def control_command(cls, prompt):
        """The control a short phrase asks for ("stop please" -> "stop"), or None."""
        words = "".join(c if c.isalnum() or c in "' " else " " for c in (prompt or "").lower()).split()
        if not words or len(words) > 7:
            return None
        changed = True
        while changed and words:
            changed = False
            for filler in cls._FILLER:
                part = filler.split()
                if words[:len(part)] == part and len(words) > len(part):
                    words, changed = words[len(part):], True
                if words[-len(part):] == part and len(words) > len(part):
                    words, changed = words[:-len(part)], True
        half = len(words) // 2
        if half and len(words) % 2 == 0 and words[:half] == words[half:]:
            words = words[:half]  # "shut up, shut up"
        said = " ".join(words)
        for command, phrases in cls.CONTROLS.items():
            if said in phrases:
                return command
        return None

    def control(self, prompt, target):
        command = self.control_command(prompt)
        if command is None:
            return False
        self.cancel()
        if command == "go to sleep":
            self.state.reset_to_passive()
        elif command == "new conversation":
            self.state.conversation_history.clear()
            # Reset after any cancelled backend finishes, before the next turn.
            def reset():
                self.dispatcher.reset_sessions(target)
                if self.on_reset:
                    self.on_reset(target)
            self.executor.submit(reset)
            self.last_reply = None
        elif command == "repeat that" and self.last_reply:
            reply = self.last_reply
            self.submit(TurnContext(), lambda ctx: self.speak(*reply, ctx))
        return True

    def close(self):
        self.cancel()
        self.executor.shutdown(wait=False, cancel_futures=True)
