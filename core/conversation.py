"""Run turns one after another, in the order asked, while transcription and spoken controls stay responsive."""
from concurrent.futures import ThreadPoolExecutor
import threading
import time
from core.turn_context import TurnContext


class Conversation:
    """Turns run one at a time, in the order they were asked. A question asked
    while another is being worked on reaches it at once when its assistant can
    take more words mid-turn, and otherwise waits its place. Nothing said stops
    work under way except an explicit interrupt ("stop", the Escape key, a Stop
    button); what was said while it worked is still asked next, and "never
    mind" takes it back."""

    def __init__(self, state, tts, dispatcher, feed=None):
        self.state, self.tts, self.dispatcher = state, tts, dispatcher
        # Optional core.live_feed.LiveFeed: who is thinking and speaking, for a screen
        self.feed = feed
        self.on_cancel = None
        self.on_reset = None
        # The turn being worked on or spoken, and the turns waiting behind it, oldest first
        self.context = None
        self.waiting = []
        self.future = None   # of the turn submitted last
        self.last_reply = None
        # The last question sent: (target, its turn, time of its last word)
        self.last_sent = None
        # The core.project.Project the team is working on, while it runs
        self.job = None
        # Targets whose work the user stopped on purpose, until they are told
        self.stopped = set()
        self.lock = threading.RLock()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="turn")

    def _settle(self):
        """With nothing running or waiting, the listener is no longer busy."""
        if self.context is None and not self.waiting:
            self.state.finish_turn()

    def _stop_running(self, replaced: bool = False):
        if self.context is None:
            return False
        if not replaced and self.context.target and self.context.work_started_at is not None:
            self.stopped.add(self.context.target)
        self.context.cancel()
        if self.on_cancel:
            self.on_cancel()
        self.tts.stop()
        if self.feed and self.feed.interrupt() and not replaced:
            self.feed.emit("interrupted")
        return True

    def interrupt(self, drop_waiting: bool = False) -> bool:
        """Stop the turn under way. The questions waiting behind it are kept
        and asked next, unless `drop_waiting` (a new conversation, closing).
        True when there was anything to stop."""
        with self.lock:
            dropped = list(self.waiting) if drop_waiting else []
            for context in dropped:
                context.cancel()
                self.waiting.remove(context)
            stopped = self._stop_running()
            if not stopped:
                self.tts.stop()
            if self.waiting:
                self._settle()
            else:
                self.state.finish_turn()
            return stopped or bool(dropped)

    def cancel(self) -> bool:
        """Stop everything, waiting questions included (close() and older callers)."""
        return self.interrupt(drop_waiting=True)

    def withdraw_last(self) -> bool:
        """Take back the newest question: the last one waiting, or, with none
        waiting, the one being worked on."""
        with self.lock:
            if self.waiting:
                self.waiting.pop().cancel()
                self._settle()
                return True
            stopped = self._stop_running()
            return stopped

    def take_stopped(self) -> set:
        """The targets whose work was stopped on purpose since the last call.
        Whoever is asked next is told, so it does not pick the stopped work up again."""
        with self.lock:
            stopped, self.stopped = self.stopped, set()
            return stopped

    def may_restart(self, context, quiet_seconds: float) -> bool:
        """Whether a turn may be asked again from the start to take in more
        words. Not once it has started doing something; and when what answers
        cannot say what it is doing, not after `quiet_seconds` of work."""
        with self.lock:
            if context is not self.context:
                return True   # waiting, or already over: nothing under way to lose
            if context.acted.is_set():
                return False
            started = context.work_started_at
            return started is None or time.monotonic() - started < quiet_seconds

    def hush(self):
        """Stop the voice, not the work: the turn under way finishes and its
        reply is shown, but no more of it is spoken."""
        with self.lock:
            if self.context is not None:
                self.context.hushed.set()
        self.tts.stop()

    def barge_in(self):
        """The user started talking over a reply. The voice stops; whoever is
        still working carries on, and "stop" is what ends the work."""
        job = self.working_job()
        if job is not None:
            job.hush()
            self.tts.stop()
            return
        self.hush()

    def working_job(self):
        """The job the team is still working on. None once its result is in,
        though the lead may still be saying it: from then on what the user
        says is a new turn, not an addition to the job."""
        job = self.job
        return job if job is not None and not job.board.finished else None

    def busy_with(self):
        """The turn under way, or None."""
        with self.lock:
            return self.context

    def queued(self):
        """The turns waiting their place, oldest first."""
        with self.lock:
            return list(self.waiting)

    def submit(self, context, work, target=None, prompt=None, spoken_until=None, replaces=None):
        """Run `work(context)` after the turns already asked for. `replaces` is
        a turn this one carries on (the same question with more words): if it
        is the one under way it is stopped first."""
        with self.lock:
            if replaces is not None and self.context is replaces:
                self._stop_running(replaced=True)
            elif replaces in self.waiting:
                self.waiting.remove(replaces)
                replaces.cancel()
            context.target, context.prompt = target, prompt or ""
            self.waiting.append(context)
            if prompt:
                self.last_sent = (target, context, spoken_until or time.monotonic())
            self.state.begin_turn()

            def run():
                with self.lock:
                    if context not in self.waiting:
                        return   # dropped while it waited
                    self.waiting.remove(context)
                    self.context = context
                    context.work_started_at = time.monotonic()
                if self.feed:
                    self.feed.begin(context.id)
                try:
                    if not context.cancelled.is_set():
                        work(context)
                finally:
                    with self.lock:
                        if self.context is context:
                            self.context = None
                        self._settle()
                    if self.feed:
                        self.feed.end(context.id)
            self.future = self.executor.submit(run)

    def add_to_waiting(self, target, words, spoken_until=None):
        """Add `words` to the newest waiting question when it is for the same
        target, so several things said while someone works arrive as one
        question. Returns that turn, or None when there is none to add to."""
        with self.lock:
            if not self.waiting:
                return None
            context = self.waiting[-1]
            if context.target != target or not context.prompt or not context.joinable \
                    or context.cancelled.is_set():
                return None
            context.prompt = f"{context.prompt} {words}"
            self.last_sent = (target, context, spoken_until or time.monotonic())
            return context

    def continuation_of(self, target, started_at, window):
        """The turn of the last question to `target` if speech starting at `started_at`
        carries it on: it began within `window` seconds of that question's last word and
        before the reply had been spoken in full. A natural pause longer than the
        end-of-speech silence otherwise splits one sentence into two turns, and with
        fast replies the first half is answered before the rest is said."""
        with self.lock:
            if not self.last_sent or started_at is None:
                return None
            sent_target, context, spoken_until = self.last_sent
            if sent_target != target or not 0 <= started_at - spoken_until <= window:
                return None
            finished = getattr(context, "reply_finished_at", None)
            if finished is not None and finished <= started_at:
                return None
            return context

    def record_turn(self, member, prompt, reply, context):
        with self.lock:
            if context.cancelled.is_set():
                return False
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
            if context.hushed.is_set():
                return
        self.tts.speak(text, voice_file=voice, speaker_id=speaker, context=context, **self._shown(who, context))
        if self.feed and who:
            self.feed.idle(context.id, who)
        if not context.cancelled.is_set():
            context.reply_finished_at = time.monotonic()

    def speak_stream(self, feed, voice, speaker, context, who=None):
        """Speak sentences from a SentenceFeed as they arrive."""
        if context.cancelled.is_set() or context.hushed.is_set():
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
        "go to sleep": ("go to sleep", "sleep", "go back to sleep", "stop listening"),
        # What people say when the follow-up window caught words meant for
        # someone else in the room or on the phone: the question is taken back
        "never mind": ("not you", "not talking to you", "i'm not talking to you", "i wasn't talking to you",
                       "wasn't talking to you", "never mind", "nevermind", "forget it"),
        "new conversation": ("new conversation", "start a new conversation", "start over", "fresh start",
                             "forget this conversation"),
        # Said over a reply: the point was taken, so the voice stops and nothing is
        # asked (mcbeak.py checks it was said over a reply; said otherwise it is an
        # ordinary answer, such as "okay" to a question)
        "got it": ("okay", "ok", "okay okay", "got it", "gotcha", "alright", "all right", "understood", "i understand",
                   "i see", "makes sense", "that makes sense", "cool", "sounds good", "fair enough", "yep", "yup",
                   "mm hmm", "uh huh", "right", "i got it", "okay got it"),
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
        if command is None or command == "got it":
            return False   # "got it" is handled by the listener, which knows whether it was said over a reply
        if command == "stop":
            self.interrupt()
        elif command == "go to sleep":
            self.barge_in()
            self.state.reset_to_passive()
        elif command == "never mind":
            self.withdraw_last()
            self.tts.stop()
            self.state.reset_to_passive()
        elif command == "new conversation":
            self.interrupt(drop_waiting=True)
            self.state.conversation_history.clear()
            # Reset after any cancelled backend finishes, before the next turn.
            def reset():
                self.dispatcher.reset_sessions(target)
                if self.on_reset:
                    self.on_reset(target)
            self.executor.submit(reset)
            self.last_reply = None
        elif command == "repeat that":
            self.tts.stop()
            if self.last_reply:
                reply = self.last_reply
                self.submit(TurnContext(), lambda ctx: self.speak(*reply, ctx))
        return True

    def close(self):
        self.cancel()
        self.executor.shutdown(wait=False, cancel_futures=True)
