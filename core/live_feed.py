"""What the listener is doing right now, for a screen that shows the conversation.

Kept in memory only and never written anywhere. It is served by the status
endpoint's `GET /live` (core/status_server.py), which exists only when a
status port was asked for and answers on 127.0.0.1.

Two parts:

- events: a short numbered history (what was asked, each reply, notes, and
  "step" events: each command, its output and the text an assistant writes,
  for the terminal panel). A reader passes the last number it saw and gets
  what came after.
- members: each team member's state in the turn under way (thinking, ready,
  speaking), the reply text so far and the sentence being spoken.

Speech that named no one is counted here, never quoted.
"""
import threading
import time
from collections import deque
from typing import Dict, List, Optional

IDLE, THINKING, READY, SPEAKING = "idle", "thinking", "ready", "speaking"


class LiveFeed:
    # Enough for the conversation and the terminal panel's steps (each tool call,
    # its output and each piece of text is one event)
    def __init__(self, keep: int = 2000):
        self._lock = threading.Lock()
        self._events: deque = deque(maxlen=keep)
        self._seq = 0
        self._turn: Optional[str] = None
        self._members: Dict[str, dict] = {}
        # Lets a reader tell a restarted listener (numbers start again) from a quiet one
        self.started = time.time()

    # -- events ------------------------------------------------------------
    def emit(self, kind: str, **fields) -> int:
        with self._lock:
            self._seq += 1
            self._events.append({"seq": self._seq, "at": time.time(), "type": kind, **fields})
            return self._seq

    def since(self, seq: int) -> List[dict]:
        with self._lock:
            return [dict(e) for e in self._events if e["seq"] > seq]

    @property
    def seq(self) -> int:
        with self._lock:
            return self._seq

    # -- the turn under way ------------------------------------------------
    @property
    def turn(self) -> Optional[str]:
        with self._lock:
            return self._turn

    def begin(self, turn: str):
        """A new turn replaces whatever was under way; late calls from the
        old one (a cancelled assistant still returning) are then ignored."""
        with self._lock:
            self._turn = turn
            self._members.clear()

    def end(self, turn: str):
        with self._lock:
            if self._turn == turn:
                self._turn = None
                self._members.clear()

    def interrupt(self) -> bool:
        """Drop the turn under way. True when someone was thinking or speaking."""
        with self._lock:
            active = any(m["state"] != IDLE for m in self._members.values())
            self._turn = None
            self._members.clear()
            return active

    def _member(self, turn: str, key: str) -> Optional[dict]:
        if turn != self._turn:
            return None
        return self._members.setdefault(key, {"state": IDLE, "text": "", "saying": "", "said": 0, "since": time.time()})

    def _set(self, turn: str, key: str, state: str, **fields):
        with self._lock:
            member = self._member(turn, key)
            if member is None:
                return
            if member["state"] != state:
                member["since"] = time.time()
            member["state"] = state
            member.update(fields)

    def thinking(self, turn: str, key: str):
        self._set(turn, key, THINKING, text="", saying="", said=0)

    def typing(self, turn: str, key: str, piece: str):
        """More of a reply that is still being written."""
        with self._lock:
            member = self._member(turn, key)
            if member is not None and piece:
                member["text"] += piece

    def ready(self, turn: str, key: str, text: str):
        """The whole reply arrived and waits for its turn to be spoken."""
        with self._lock:
            member = self._member(turn, key)
            if member is None:
                return
            if member["state"] != SPEAKING:
                member["state"], member["since"] = READY, time.time()
            member["text"] = text or member["text"]

    def speaking(self, turn: str, key: str, sentence: str = ""):
        with self._lock:
            member = self._member(turn, key)
            if member is None:
                return
            if member["state"] != SPEAKING:
                member["state"], member["since"] = SPEAKING, time.time()
            if sentence:
                member["saying"] = sentence
                member["said"] += 1

    def idle(self, turn: str, key: str):
        self._set(turn, key, IDLE, saying="")

    def members(self) -> Dict[str, dict]:
        with self._lock:
            return {key: dict(m) for key, m in self._members.items()}
