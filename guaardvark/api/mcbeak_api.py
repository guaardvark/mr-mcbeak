"""Guaardvark's API for Mr. McBeak, under /api/mcbeak.

    GET       /status     the listener's /health, or {"running": false}
    GET       /live       the conversation as it happens (the listener's /live), this machine only
    GET       /live/stream  the same, as one held event stream
    POST      /listening  {"on": bool}: open or close the microphone; the listener keeps running
    POST      /attention  {"target": member}: that member listens, as if called by name (a click on its card)
    POST      /interrupt  stop whoever is working (what was said meanwhile is asked next), this machine only
    GET, PUT  /team       ~/.config/mcbeak/team.yaml, through core/team.py's rules
    GET       /voice-sample  one line spoken in a voice (WAV), to hear it before choosing it
    GET, PUT  /settings   ~/.config/mcbeak/settings.yaml, checked as a start checks it

The files are read and written by ../bridge.py in a process of its own, run
with Mr. McBeak's interpreter. Starting and stopping the listener is the
plugin's job (/api/plugins/mcbeak/start and /stop).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from flask import Blueprint, Response, request, stream_with_context

from backend.utils import auth_guard
from backend.utils.response_utils import error_response, success_response

mcbeak_bp = Blueprint("mcbeak", __name__, url_prefix="/api/mcbeak")

# The extension folder is usually a symlink into the checkout; resolve it to find the app.
MCBEAK_ROOT = Path(__file__).resolve().parents[2]
BRIDGE = MCBEAK_ROOT / "guaardvark" / "bridge.py"
LISTENER = f"http://127.0.0.1:{int(os.environ.get('MCBEAK_STATUS_PORT') or 8214)}"
STATUS_URL = f"{LISTENER}/health"
# The team and settings decide which programs a spoken word may run and with
# what permissions, so they change only from a browser on this machine.
NOT_HERE = "The voice team is changed at the machine itself. Open this page in a browser on that machine."
# What was said and answered is shown where it was said.
LIVE_NOT_HERE = "The live conversation shows on the machine itself. Open this page in a browser on that machine."
# No proxy from the environment: the status endpoint is on this machine.
_local = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _python() -> str:
    own = MCBEAK_ROOT / ".venv" / "bin" / "python"
    return str(own) if own.is_file() else sys.executable


def _bridge(command: str, payload: dict | None = None, raw: bool = False):
    """Run one bridge command. `raw` returns its data (or an error response)
    instead of wrapping it as a success response."""
    try:
        done = subprocess.run(
            [_python(), str(BRIDGE), command],
            input=json.dumps(payload) if payload is not None else None,
            capture_output=True, text=True, timeout=40, cwd=str(MCBEAK_ROOT),
        )
        result = json.loads(done.stdout)
    except subprocess.TimeoutExpired:
        return error_response("Mr. McBeak's settings helper did not answer in time.", 504)
    except (OSError, ValueError) as err:
        return error_response(f"Mr. McBeak's settings helper failed: {err}", 500)
    if not result.get("ok"):
        return error_response(result.get("error") or "The change was refused.", 422)
    return result["data"] if raw else success_response(result["data"])


@mcbeak_bp.route("/status", methods=["GET"])
def status():
    try:
        with _local.open(STATUS_URL, timeout=2) as reply:
            health = json.loads(reply.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, ValueError):
        return success_response({"running": False})
    if not isinstance(health, dict):
        return success_response({"running": False})
    return success_response({**health, "running": True})


def _live(since: int) -> dict:
    """What the listener is doing now and what was said since `since`. {"running": false}
    when it is not up; {"running": true, "live": false} for a copy too old to say."""
    try:
        with _local.open(f"{LISTENER}/live?since={since}", timeout=2) as reply:
            doc = json.loads(reply.read().decode("utf-8"))
    except urllib.error.HTTPError:
        return {"running": True, "live": False}
    except (urllib.error.URLError, OSError, ValueError):
        return {"running": False}
    if not isinstance(doc, dict):
        return {"running": False}
    return {**doc, "running": True, "live": True}


@mcbeak_bp.route("/live", methods=["GET"])
def live():
    if not auth_guard.request_is_from_this_machine():
        return error_response(LIVE_NOT_HERE, 403)
    return success_response(_live(request.args.get("since", default=0, type=int) or 0))


# How often an open page is sent the state while the listener runs, and while it does not
STREAM_EVERY_S, STREAM_IDLE_S = 0.2, 2.0


@mcbeak_bp.route("/live/stream", methods=["GET"])
def live_stream():
    """/live as server-sent events over one held connection. A browser keeps few
    connections to one site, and a page that asks several times a second waits
    behind whatever else holds them; a held stream does not.

    `since` and `started` are the last event number the page has and the
    listener start it belongs to; a different listener is read from its beginning."""
    if not auth_guard.request_is_from_this_machine():
        return error_response(LIVE_NOT_HERE, 403)
    since = request.args.get("since", default=0, type=int) or 0
    known = request.args.get("started", default=None, type=float)

    def events():
        cursor, started = since, known
        while True:
            doc = _live(cursor)
            if doc.get("live") and doc.get("started") != started:
                if started is not None or cursor:
                    cursor = 0
                    doc = _live(0)
                started = doc.get("started")
            if doc.get("events"):
                cursor = doc["events"][-1]["seq"]
            yield f"data: {json.dumps(doc, separators=(',', ':'))}\n\n"
            time.sleep(STREAM_EVERY_S if doc.get("live") else STREAM_IDLE_S)

    return Response(stream_with_context(events()), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@mcbeak_bp.route("/interrupt", methods=["POST"])
def interrupt():
    if not auth_guard.request_is_from_this_machine():
        return error_response(NOT_HERE, 403)
    ask = urllib.request.Request(f"{LISTENER}/interrupt", data=b"", method="POST", headers={"X-McBeak": "interrupt"})
    try:
        with _local.open(ask, timeout=5) as reply:
            return success_response(json.loads(reply.read().decode("utf-8")))
    except urllib.error.HTTPError:
        return error_response("This listener was started before it could be stopped from here. Restart it.", 409)
    except (urllib.error.URLError, OSError, ValueError):
        return error_response("Mr. McBeak is not running.", 409)


@mcbeak_bp.route("/listening", methods=["POST"])
def listening():
    """Open or close the microphone ({"on": true|false}). Closing it leaves the
    listener, its assistants and their work running; stopping the plugin ends all of it."""
    if not auth_guard.request_is_from_this_machine():
        return error_response(NOT_HERE, 403)
    on = bool((request.get_json(silent=True) or {}).get("on"))
    ask = urllib.request.Request(f"{LISTENER}/listening", data=json.dumps({"on": on}).encode("utf-8"), method="POST",
                                 headers={"X-McBeak": "listening", "Content-Type": "application/json"})
    try:
        with _local.open(ask, timeout=10) as reply:
            return success_response(json.loads(reply.read().decode("utf-8")))
    except urllib.error.HTTPError:
        return error_response("This listener predates Stop listening without turning off. Turn it off and on once.", 409)
    except (urllib.error.URLError, OSError, ValueError):
        return error_response("Mr. McBeak is not running.", 409)


@mcbeak_bp.route("/attention", methods=["POST"])
def attention():
    """A click on a member's card ({"target": "<member>"}): that member listens for
    the follow-up window, as if called by name; a second click ends it."""
    if not auth_guard.request_is_from_this_machine():
        return error_response(NOT_HERE, 403)
    target = str((request.get_json(silent=True) or {}).get("target") or "")
    ask = urllib.request.Request(f"{LISTENER}/attention", data=json.dumps({"target": target}).encode("utf-8"),
                                 method="POST", headers={"X-McBeak": "attention", "Content-Type": "application/json"})
    try:
        with _local.open(ask, timeout=10) as reply:
            return success_response(json.loads(reply.read().decode("utf-8")))
    except urllib.error.HTTPError as err:
        if err.code == 404:
            return error_response(f"Nobody on the team is called {target}.", 404)
        return error_response("This listener predates click to talk. Turn it off and on once.", 409)
    except (urllib.error.URLError, OSError, ValueError):
        return error_response("Mr. McBeak is not running.", 409)


@mcbeak_bp.route("/voice-sample", methods=["GET"])
def voice_sample():
    import base64
    data = _bridge("voice-sample", {"voice": request.args.get("voice", ""),
                                    "voice_speaker": request.args.get("speaker", default=0, type=int) or 0,
                                    "name": request.args.get("name", "")}, raw=True)
    if not isinstance(data, dict):
        return data   # the error response
    return Response(base64.b64decode(data["wav"]), mimetype="audio/wav", headers={"Cache-Control": "no-store"})


@mcbeak_bp.route("/team", methods=["GET"])
def get_team():
    return _bridge("team-get")


@mcbeak_bp.route("/team", methods=["PUT"])
def put_team():
    if not auth_guard.request_is_from_this_machine():
        return error_response(NOT_HERE, 403)
    body = request.get_json(silent=True)
    if not isinstance(body, dict) or not isinstance(body.get("members"), list):
        return error_response('The body needs a "members" list.', 400)
    return _bridge("team-put", {"members": body["members"], "groups": body.get("groups")})


@mcbeak_bp.route("/settings", methods=["GET"])
def get_settings():
    return _bridge("settings-get")


@mcbeak_bp.route("/settings", methods=["PUT"])
def put_settings():
    if not auth_guard.request_is_from_this_machine():
        return error_response(NOT_HERE, 403)
    body = request.get_json(silent=True)
    if not isinstance(body, dict) or not ("text" in body or "settings" in body):
        return error_response('The body needs the settings as "text" or as a "settings" object.', 400)
    return _bridge("settings-put", {k: body[k] for k in ("text", "settings") if k in body})
