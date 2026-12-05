"""The Escape key in the listener's own terminal stops whoever is working.

The terminal is read a key at a time without echo while the listener runs, and
put back as it was on exit. Only a lone Escape counts: arrow and function keys
send Escape followed by more bytes, and those are ignored. Ctrl+C still works,
because signals stay on.
"""
import atexit
import os
import select
import sys
import threading
from typing import Callable


def watch(on_escape: Callable[[], None]) -> Callable[[], None]:
    """Start watching for Escape. Returns a function that puts the terminal
    back; it does nothing when standard input is not a terminal."""
    try:
        import termios
        fd = sys.stdin.fileno()
        if not os.isatty(fd):
            return lambda: None
        before = termios.tcgetattr(fd)
    except (ImportError, OSError, ValueError, AttributeError):
        return lambda: None
    raw = termios.tcgetattr(fd)
    raw[3] &= ~(termios.ICANON | termios.ECHO)
    raw[6][termios.VMIN], raw[6][termios.VTIME] = 1, 0
    termios.tcsetattr(fd, termios.TCSADRAIN, raw)
    stopped = threading.Event()

    def restore():
        if not stopped.is_set():
            stopped.set()
            try:
                termios.tcsetattr(fd, termios.TCSADRAIN, before)
            except OSError:
                pass

    def loop():
        while not stopped.is_set():
            try:
                if not select.select([fd], [], [], 0.2)[0]:
                    continue
                key = os.read(fd, 1)
            except OSError:
                return
            if not key:
                return   # the terminal went away
            if key != b"\x1b":
                continue
            # A key that sends a sequence delivers the rest at once
            if select.select([fd], [], [], 0.05)[0]:
                try:
                    os.read(fd, 16)
                except OSError:
                    return
                continue
            try:
                on_escape()
            except Exception:
                pass

    atexit.register(restore)
    threading.Thread(target=loop, daemon=True, name="escape-key").start()
    return restore
