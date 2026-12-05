"""
Guaardvark System Adapter.
Invokes local Guaardvark via REST API or CLI (`guaardvark ask "<prompt>"`).
"""
import json
import os
import uuid
import shutil
import logging
from pathlib import Path
from typing import Optional, Dict, Any
from adapters.base_adapter import BaseAdapter

logger = logging.getLogger(__name__)

DEFAULT_PORT = 5000
CHAT_PATH = "/api/enhanced-chat"


def runtime_file() -> Path:
    """Where a running Guaardvark records the port its server took."""
    return Path.home() / ".guaardvark" / "runtime.json"


def server_port(path: Optional[Path] = None) -> int:
    """The local Guaardvark's port: the one it last recorded, else the default."""
    try:
        port = int(json.loads((path or runtime_file()).read_text(encoding="utf-8")).get("backend_port"))
    except (OSError, ValueError, TypeError, AttributeError):
        return DEFAULT_PORT
    return port if 0 < port < 65536 else DEFAULT_PORT


class GuaardvarkAdapter(BaseAdapter):
    """
    Adapter for local Guaardvark autonomous AI operating system.
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(name="Guaardvark", target_id="guaardvark", config=config)
        self.cli_binary = shutil.which(config.get("cli_cmd") or "guaardvark") or "guaardvark"
        # An address set for the member wins; otherwise it is looked up on each
        # turn, so a Guaardvark restarted on another port is still found
        self._api_url = config.get("api_url") or None
        self.session_id = uuid.uuid4().hex
        self.use_rag = bool(config.get("use_rag", False))  # spoken turns want speed, not a document search

    @property
    def api_url(self) -> str:
        return self._api_url or f"http://127.0.0.1:{server_port()}{CHAT_PATH}"

    def reset_session(self):
        self.session_id = uuid.uuid4().hex

    def _api_reachable(self, timeout: float = 0.5) -> bool:
        """Whether anything accepts a connection at the API's address."""
        import socket
        from urllib.parse import urlparse
        url = urlparse(self.api_url)
        try:
            with socket.create_connection((url.hostname or "127.0.0.1", url.port or 80), timeout=timeout):
                return True
        except OSError:
            return False

    def unavailable(self):
        # Either way in is enough; the member sits out until one of them is
        # there, and speaking to it by name tries again
        if shutil.which(self.cli_binary) or self._api_reachable():
            return None
        return self._absent()

    def _absent(self) -> str:
        return (f"nothing answers at {self.api_url} and the {os.path.basename(self.cli_binary)} command is not "
                "installed; start Guaardvark (https://github.com/guaardvark/guaardvark) or install its command")

    @property
    def abilities(self) -> str:
        # The chat endpoint used here runs no tools (it logs "tools disabled on this endpoint")
        return ("the model running on this machine, answering in text: it has no tools and no file access "
                "in this session, so it cannot open or write files or make media")

    def execute(self, prompt: str, cwd: Optional[str] = None, context=None) -> str:
        if not prompt or not prompt.strip():
            return "Guaardvark online. Standing by for instructions."

        if self.readonly:
            return "Guaardvark is unavailable in read-only mode: its API and CLI do not enforce this restriction."
        if context and context.cancelled.is_set():
            return ""

        # Try REST API first (faster if backend is running)
        self.last_error = None
        try:
            resp = self.post_json(
                self.api_url,
                # bypass_rules: the endpoint otherwise picks a handler by keyword. "check", "review" or
                # "analyze" with "file", "document" or "code" anywhere in the message goes to its
                # uploaded-file handler, which answers with a list of indexed file names, and a team
                # prompt always holds "Claude Code". Seen 2026-11-28: "Hey team, mic check" got such a list.
                {"message": prompt, "session_id": self.session_id or "voice_cockpit", "use_rag": self.use_rag,
                 "bypass_rules": True},
                context=context,
            )
            if resp is None or (context and context.cancelled.is_set()):
                return ""
            if resp.status_code == 200:
                data = resp.json()
                inner = data.get("data") if isinstance(data.get("data"), dict) else data
                reply = inner.get("response") or inner.get("message") or inner.get("text")
                if isinstance(reply, str) and reply.strip():
                    return reply.strip()
                logger.warning(f"Guaardvark API gave no reply text: {str(data)[:200]}")
            else:
                logger.warning(f"Guaardvark API HTTP {resp.status_code}, falling back to CLI")
        except Exception as e:
            logger.debug(f"Guaardvark API offline ({e}), falling back to CLI")

        if context and context.cancelled.is_set():
            return ""
        if not shutil.which(self.cli_binary):
            self.last_error = self._absent()
            return f"{self.name} cannot answer: {self.last_error}."
        # Fallback to CLI
        cmd = [self.cli_binary, "--json", "--timeout", "30", "ask", prompt]
        raw = self.run_subprocess(cmd, cwd=cwd, timeout=60, context=context)
        return self._cli_reply(raw)

    @staticmethod
    def _cli_reply(raw: str) -> str:
        """`guaardvark --json ask` prints {"status": ..., "data": {"response": ..., "session_id": ...}}."""
        blob = (raw or "").strip()
        start = blob.find("{")
        if start == -1:
            return blob
        try:
            data = json.loads(blob[start:])
        except json.JSONDecodeError:
            return blob
        inner = data.get("data") if isinstance(data.get("data"), dict) else data
        for key in ("response", "message", "text"):
            val = inner.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
        return blob
