"""Cancellation and timing shared by one conversational turn."""
import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class TurnContext:
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    cancelled: threading.Event = field(default_factory=threading.Event)
    started_at: float = field(default_factory=time.monotonic)
    _audible: bool = False
    reply_finished_at: Optional[float] = None  # set when the reply was spoken in full
    # Member key -> seconds from the end of the question to that member's reply arriving
    answered: dict = field(default_factory=dict)
    # Who the turn is for and the words it carries. Words said for the same
    # target while the turn still waits its place are added to `prompt`.
    target: Optional[str] = None
    prompt: str = ""
    joinable: bool = True
    # Set when the user talked over the reply: the rest of the turn is not
    # spoken, but its work carries on and its reply is still shown and kept
    hushed: threading.Event = field(default_factory=threading.Event)
    # Words added mid-turn after the user talked over the reply: speech starts
    # again with what is written in answer to them (mcbeak.py, start_speech)
    resume_speech: bool = False
    # The core.speech_stream.SentenceFeed the reply is spoken from, while it streams
    speech_feed: Optional[object] = None
    # Set once whoever answers has started doing something (running a command,
    # reading or changing a file). From then on the turn is never restarted to
    # take in more words; they wait and are asked next.
    acted: threading.Event = field(default_factory=threading.Event)
    # When the turn's work began (None while it waits its place)
    work_started_at: Optional[float] = None

    def note_answer(self, member: str):
        self.answered.setdefault(member, round(time.monotonic() - self.started_at, 1))

    def cancel(self):
        self.cancelled.set()

    def timing(self, stage):
        logging.getLogger(__name__).info("turn=%s stage=%s elapsed=%.3fs", self.id, stage,
                                         time.monotonic() - self.started_at)

    def first_audio(self):
        if not self._audible:
            self._audible = True
            self.timing("first_audio")


class _EitherEvent:
    """Set when the turn was cancelled, or when set() was called on this one."""

    def __init__(self, turn_cancelled: threading.Event):
        self._turn, self._own = turn_cancelled, threading.Event()

    def is_set(self) -> bool:
        return self._own.is_set() or self._turn.is_set()

    def set(self):
        self._own.set()


class PartContext:
    """One member's share of a turn that several members work on. It is
    cancelled with the turn, and can be cancelled alone (the user will not
    wait for that member) while the others carry on."""

    def __init__(self, turn: TurnContext):
        self.id = turn.id
        self._turn = turn
        self.cancelled = _EitherEvent(turn.cancelled)
        self.hushed = turn.hushed
        self.acted = turn.acted

    def cancel(self):
        self.cancelled.set()

    def timing(self, stage):
        self._turn.timing(stage)
