"""A status endpoint for a host program that starts and watches the listener.

Off unless a port is given (`--status-port N` or $MCBEAK_STATUS_PORT). It
binds to 127.0.0.1 only and answers two requests.

`GET /health`:

    {"status": "ok", "version": "0.1.0", "listening": true,
     "team": ["Claude Code", "Grok"], "integration": {"mode": "standalone"}}

`status` is "starting" until the microphone is open. Only the fields above are
sent there: nothing that was heard or said.

`GET /live?since=N` is the conversation as it happens, for a screen on this
machine: each member's state and reply text, the microphone level, and the
questions and replies numbered after N (core/live_feed.py). It carries what
was said to the team and what the team answered; speech that named no one is
only counted. It is held in memory and goes nowhere but to whoever asks this
address.

`POST /interrupt` stops whoever is working and drops the questions waiting,
like the Escape key in the listener's terminal. It must carry the header
`X-McBeak: interrupt`, which a web page on another site cannot send here.
"""
import json
import logging
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable, Mapping, Optional
from urllib.parse import parse_qs, urlsplit

from core.version import __version__

logger = logging.getLogger(__name__)

HOST = "127.0.0.1"
PORT_ENV = "MCBEAK_STATUS_PORT"


def integration_mode(env: Optional[Mapping[str, str]] = None) -> str:
    """"guaardvark" when a Guaardvark install started this copy, else "standalone"."""
    env = os.environ if env is None else env
    return "guaardvark" if env.get("GUAARDVARK_ROOT") else "standalone"


def port_from(flag: Optional[int] = None, env: Optional[Mapping[str, str]] = None) -> Optional[int]:
    """The port asked for on the command line or in the environment, or None for no endpoint."""
    env = os.environ if env is None else env
    raw = flag if flag is not None else (env.get(PORT_ENV) or "").strip()
    if raw in (None, ""):
        return None
    try:
        port = int(raw)
    except (TypeError, ValueError):
        raise ValueError(f"The status port must be a number, not {raw!r}.")
    if not 0 <= port <= 65535:
        raise ValueError(f"The status port must be between 0 and 65535, not {port}.")
    return port


def health(state: Mapping) -> dict:
    """The /health document. `state` supplies status, listening and team; any
    other key it carries is left out."""
    return {
        "status": str(state.get("status") or "starting"),
        "version": __version__,
        "listening": bool(state.get("listening")),
        "team": [str(name) for name in (state.get("team") or [])],
        "integration": {"mode": integration_mode()},
    }


class StatusServer:
    """Serves /health, and /live when `live` is given, on the loopback
    interface from a daemon thread. `live(since)` returns the /live document."""

    def __init__(self, port: int, state: Callable[[], Mapping], live: Optional[Callable[[int], Mapping]] = None,
                 interrupt: Optional[Callable[[], bool]] = None, listen: Optional[Callable[[bool], bool]] = None,
                 attend: Optional[Callable[[str], Mapping]] = None):
        self._state = state
        self._live = live
        self._interrupt = interrupt
        # listen(on) opens or closes the microphone and returns whether it is open
        self._listen = listen
        # attend(member) does what calling that member by name does (a click on its card)
        self._attend = attend
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                url = urlsplit(self.path)
                if url.path == "/live" and owner._live is not None:
                    try:
                        since = int((parse_qs(url.query).get("since") or ["0"])[0])
                    except ValueError:
                        since = 0
                    try:
                        body = dict(owner._live(since))
                    except Exception:
                        logger.exception("Status endpoint could not read the live conversation")
                        return self._send(500, {"error": "live view unavailable"})
                    return self._send(200, body)
                if url.path != "/health":
                    return self._send(404, {"error": "not found"})
                try:
                    body = health(owner._state())
                except Exception:
                    logger.exception("Status endpoint could not read the listener's state")
                    return self._send(500, {"error": "status unavailable"})
                self._send(200, body)

            def do_POST(self):
                if urlsplit(self.path).path == "/attention" and owner._attend is not None:
                    if self.headers.get("X-McBeak") != "attention":
                        return self._send(403, {"error": "the X-McBeak: attention header is required"})
                    try:
                        size = int(self.headers.get("Content-Length") or 0)
                        target = str(json.loads(self.rfile.read(size) or b"{}").get("target") or "")
                    except (ValueError, AttributeError):
                        return self._send(400, {"error": 'send {"target": "<member>"}'})
                    try:
                        return self._send(200, dict(owner._attend(target)))
                    except KeyError:
                        return self._send(404, {"error": f"nobody on the team is called {target!r}"})
                    except Exception:
                        logger.exception("Status endpoint could not turn the attention")
                        return self._send(500, {"error": "the attention could not be turned"})
                if urlsplit(self.path).path == "/listening" and owner._listen is not None:
                    if self.headers.get("X-McBeak") != "listening":
                        return self._send(403, {"error": "the X-McBeak: listening header is required"})
                    try:
                        size = int(self.headers.get("Content-Length") or 0)
                        on = bool(json.loads(self.rfile.read(size) or b"{}").get("on"))
                    except (ValueError, AttributeError):
                        return self._send(400, {"error": 'send {"on": true} or {"on": false}'})
                    try:
                        return self._send(200, {"listening": bool(owner._listen(on))})
                    except Exception:
                        logger.exception("Status endpoint could not switch the microphone")
                        return self._send(500, {"error": "the microphone could not be switched"})
                if urlsplit(self.path).path != "/interrupt" or owner._interrupt is None:
                    return self._send(404, {"error": "not found"})
                if self.headers.get("X-McBeak") != "interrupt":
                    return self._send(403, {"error": "the X-McBeak: interrupt header is required"})
                try:
                    stopped = bool(owner._interrupt())
                except Exception:
                    logger.exception("Status endpoint could not interrupt")
                    return self._send(500, {"error": "interrupt failed"})
                self._send(200, {"stopped": stopped})

            def _send(self, code: int, body: dict):
                data = json.dumps(body).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, fmt, *args):
                logger.debug("status endpoint: " + fmt, *args)

        self._server = ThreadingHTTPServer((HOST, port), Handler)
        self._server.daemon_threads = True
        self._thread: Optional[threading.Thread] = None

    @property
    def port(self) -> int:
        return self._server.server_address[1]

    def start(self) -> int:
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True, name="status-server")
        self._thread.start()
        return self.port

    def stop(self):
        self._server.shutdown()
        self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
