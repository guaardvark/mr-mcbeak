"""A way to tell the listening copy to do something from another terminal.

The listener opens a Unix socket beside its lock file, readable by this user
only. `mcbeak --interrupt` writes one word to it, so a desktop keyboard shortcut
can stop whoever is working without the listener's window having the focus.
"""
import logging
import os
import socket
import threading
from pathlib import Path
from typing import Callable, Dict, Optional

from core.single_instance import lock_path

logger = logging.getLogger(__name__)


def socket_path() -> Path:
    return lock_path().with_name("control.sock")


class ControlSocket:
    """Runs `commands[word]()` for each word a client sends, and answers with
    what it returned ("ok" for None)."""

    def __init__(self, commands: Dict[str, Callable[[], Optional[str]]], path: Optional[Path] = None):
        self.commands, self.path = commands, Path(path) if path else socket_path()
        self._server: Optional[socket.socket] = None

    def start(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.path.unlink()
        except FileNotFoundError:
            pass
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.bind(str(self.path))
        os.chmod(self.path, 0o600)
        server.listen(4)
        self._server = server
        threading.Thread(target=self._serve, daemon=True, name="control-socket").start()

    def _serve(self):
        while True:
            try:
                client, _ = self._server.accept()
            except OSError:
                return
            with client:
                try:
                    client.settimeout(2.0)
                    word = client.recv(64).decode("utf-8", "replace").strip()
                    command = self.commands.get(word)
                    answer = "unknown" if command is None else (command() or "ok")
                    client.sendall(str(answer).encode("utf-8"))
                except Exception:
                    logger.exception("Control socket request failed")

    def stop(self):
        if self._server is not None:
            self._server.close()
            try:
                self.path.unlink()
            except OSError:
                pass


def send(word: str, path: Optional[Path] = None, timeout: float = 3.0) -> Optional[str]:
    """Send one word to the listening copy. Returns its answer, or None when no
    copy is listening on the socket (not running, or started before it had one)."""
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            client.settimeout(timeout)
            client.connect(str(path or socket_path()))
            client.sendall(word.encode("utf-8"))
            return client.recv(256).decode("utf-8", "replace")
    except OSError:
        return None
