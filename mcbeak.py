#!/usr/bin/env python3
"""
Voice cockpit: hands-free spoken conversations with Claude Code, Grok,
Antigravity, Cursor and Guaardvark, one at a time or all together.
"""
import os
import sys
import time
import yaml
import signal
import threading
import logging
import argparse
import faulthandler
import itertools
import re
from pathlib import Path
from typing import Optional

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

# Telemetry off before anything loads ONNX Runtime or huggingface_hub or starts
# an assistant CLI (see core/privacy.py)
from core.privacy import disable_telemetry
disable_telemetry()

from core.text_sanitizer import clean_text_for_tts, extract_speakable_text
from core.wake_word_matcher import MultiTargetWakeWordMatcher, levenshtein_distance
from core.stt_engine import STTEngine, is_whisper_hallucination
from core.tts_engine import TTSEngine
from core.audio_recorder import AudioRecorder
from core.state_manager import StateManager
from core.conversation import Conversation
from core.turn_context import PartContext, TurnContext
from core.thinking_cue import start_thinking_cue
from core import approval
from core import local_settings
from core import team
from core.sessions import SessionStore
from core.live_feed import LiveFeed
from core.speech_stream import SentenceFeed
from core.council import build_prompt, run_council, with_lead_in
from core import project as teamwork
from core.single_instance import InstanceLock, describe, other_copies, stop_copies
from core.status_server import StatusServer, port_from
from core.diagnostics import validate_config
from adapters.dispatcher import AdapterDispatcher
from terminal.tmux_bridge import TmuxBridge

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger("cockpit")


def console_detail(verbose: bool):
    """The terminal shows the conversation; technical lines go to the log file
    (and to the terminal too with --verbose). Warnings and errors always show."""
    for handler in logging.getLogger().handlers:
        if type(handler) is logging.StreamHandler:
            handler.setLevel(logging.INFO if verbose else logging.WARNING)


def _style(code: str, text: str) -> str:
    return f"\x1b[{code}m{text}\x1b[0m" if sys.stdout.isatty() else text


def show_you(name: str, prompt: str, how: str = ""):
    note = _style("2", f" ({how})") if how else ""
    print(f"\n{_style('1', 'You')} → {name}{note}: {prompt}", flush=True)


def show_reply(name: str, reply: str):
    print(f"{_style('1;36', name)}: {reply.strip()}", flush=True)


def show_note(text: str):
    print(_style("2", f"  {text}"), flush=True)


def load_config(config_path: str = "config.yaml") -> dict:
    full_path = PROJECT_ROOT / config_path
    if not full_path.exists():
        raise FileNotFoundError(f"Config file not found at: {full_path}")
    with open(full_path, "r", encoding="utf-8") as f:
        return local_settings.apply(yaml.safe_load(f) or {})


def log_path() -> Path:
    """Where the conversation log is kept on this machine (never sent anywhere)."""
    state = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state")
    return state / "mcbeak" / "mcbeak.log"


def start_file_log():
    from logging.handlers import RotatingFileHandler
    path = log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(path, maxBytes=2_000_000, backupCount=3, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S"))
    logging.getLogger().addHandler(handler)


def app_name(config: dict) -> str:
    return str((config.get("system") or {}).get("name") or "Voice Cockpit")


def bare_name(phrase: str) -> str:
    """'hey grok' -> 'Grok'."""
    words = phrase.strip().split()
    while len(words) > 1 and words[0].lower() in ("hey", "ok", "okay", "hi", "hello", "yo"):
        words = words[1:]
    return " ".join(w.capitalize() for w in words)


def rest_of_name(name: str, words: str, wake_words=None) -> bool:
    """Whether `words`, heard after a member's wake word, are only the rest of
    its name: "Claude Code" is often heard as "Claude, coat." and that is the
    name on its own, not a question about a coat."""
    called = team.spoken((wake_words or [name])[0]).split()
    called = [w for w in called if w not in MultiTargetWakeWordMatcher.DEFAULT_PREFIXES]
    rest = [w for w in team.spoken(name).split() if w not in called]
    said = team.spoken(words).split()
    if not rest or len(said) != len(rest):
        return False
    for heard, want in zip(said, rest):
        if heard[0] != want[0] or levenshtein_distance(heard, want) > max(len(heard), len(want)) // 2:
            return False
    return True


def hint_words(config: dict) -> str:
    """Names Whisper should expect: the coordinator name and each assistant's first wake word."""
    stt_cfg = config.get("stt") or {}
    if stt_cfg.get("hint_words"):
        return str(stt_cfg["hint_words"])
    names = [app_name(config)] if config.get("coordinator_wake_words") else []
    for key, a in (config.get("assistants") or {}).items():
        names += [bare_name(w) for w in (a.get("wake_words") or [key])[:1]]
    # Assistants that could be asked to join, so "ask Codex to join" is heard right
    names += list(config.get("known_names") or [])
    names += [g["name"] for g in (config.get("groups") or {}).values()]
    return ", ".join(dict.fromkeys(n for n in names if n))


def whisper_lead_in(config: dict) -> str:
    """The names as a sentence Whisper reads before each clip, e.g. "Mr. McBeak,
    Claude, Grok, .... Hey Claude, hey Grok, Mr. McBeak, hey team." """
    stt_cfg = config.get("stt") or {}
    if str(stt_cfg.get("hint_style", "lead_in")).lower() != "lead_in":
        return ""
    names = [bare_name(w) for a in (config.get("assistants") or {}).values()
             for w in (a.get("wake_words") or [])[:1]]
    calls = [f"Hey {n}" if i == 0 else f"hey {n}" for i, n in enumerate(names[:2])]
    if config.get("coordinator_wake_words"):
        calls.append(app_name(config))
    calls.append("hey team")
    return f"{hint_words(config)}. {', '.join(calls)}."


def second_opinion(text: str, match, audio, name_stt, matcher, active_target=None):
    """When the main model heard no assistant name, let the name-check model
    (small.en, steadier on a short leading name) listen once more. Its version
    is taken only when it starts with a configured wake phrase exactly, so a
    near-homophone mid-sentence ("Mr. Gurr" heard as "Mr. Grok") does not wake
    anyone. Returns (text, match)."""
    if match.detected or name_stt is None:
        return text, match
    other, _ = name_stt.transcribe(audio)
    retry = matcher.match(other, active_target=active_target)
    words = " ".join(re.sub(r"[^a-z ]", " ", other.lower()).split())
    if retry.detected and retry.similarity >= 1.0 and words.startswith(retry.matched_phrase or "\0"):
        if greeted_someone_else(text, retry.matched_phrase):
            logger.info(f"Name check heard a name the main model did not; kept the main model's "
                        f"greeting to someone else ({len(text.split())} words)")
            return text, match
        logger.info(f"Name check heard {other!r} (main model: {text!r})")
        return other, retry
    return text, match


def greeted_someone_else(text: str, phrase: str) -> bool:
    """True when the main model heard a greeting and a name that is nothing
    like the one the name check heard: "Hey Doug" is someone else, so the name
    check's "Hey Claude" must not wake Claude. A name the main model dropped
    ("Are you there?") or garbled ("Blonde, what is ...") is still rescued."""
    heard = re.sub(r"[^a-z ]", " ", (text or "").lower()).split()
    if len(heard) < 2 or heard[0] not in MultiTargetWakeWordMatcher.DEFAULT_PREFIXES:
        return False
    name = [w for w in (phrase or "").split() if w not in MultiTargetWakeWordMatcher.DEFAULT_PREFIXES]
    if not name:
        return False
    other, want = heard[1], name[0]
    return 1.0 - levenshtein_distance(other, want) / max(len(other), len(want)) < 0.5


class Roster:
    """The team as the listener uses it. Reloaded in place when the team file
    changes, so the objects handed out here (names, council, dispatcher) stay
    the same ones."""

    def __init__(self, config: dict, sessions=None, warm: bool = False):
        self.dispatcher = AdapterDispatcher({}, sessions=sessions)
        # The listener keeps each member ready between questions; one-off
        # commands do not
        self.warm = warm
        self.names: dict = {}
        self.council: list = []
        # Members sitting out team questions, with the reason (program missing,
        # not signed in, no answer); speaking to one directly brings it back
        self.benched: dict = {}
        # "group:<name>" -> member keys: part of the team asked together
        self.groups: dict = {}
        self.matcher = None
        self.load(config)

    def load(self, config: dict):
        """Returns (added keys, removed keys)."""
        self.config = config
        self.members = config.get("assistants") or {}
        council_cfg = config.get("council") or {}
        self.matcher = MultiTargetWakeWordMatcher(
            config_assistants=self.members,
            coordinator_wake_words=config.get("coordinator_wake_words") or [],
            council_wake_words=council_cfg.get("wake_words", ["team", "hey team", "everyone", "hey everyone"]),
            coordinator_variants=config.get("coordinator_variants") or [],
        )
        added, removed = self.dispatcher.update(self.members)
        names = {k: a.get("name", k.title()) for k, a in self.members.items()}
        for k, a in self.members.items():
            names.setdefault(a.get("target_id", k), a.get("name", k.title()))
        self.names.clear()
        self.names.update(names)
        self.council[:] = [m for m in (council_cfg.get("members") or list(self.members)) if m in self.dispatcher.adapters]
        self.groups.clear()
        for key, group in (config.get("groups") or {}).items():
            self.groups[key] = [m for m in group["members"] if m in self.dispatcher.adapters]
            self.names[key] = group["name"]
            self.matcher.register_target(key, group["wake_words"])
        self.dispatcher.groups = self.groups
        for key in removed:
            self.benched.pop(key, None)
        for key in added:
            self.benched.pop(key, None)
            reason = self.dispatcher.adapters[key].unavailable()
            if reason:
                self.benched[key] = reason
            elif self.warm:
                self.dispatcher.adapters[key].warm()
        return added, removed

    def answering(self, target: str = "team") -> list:
        """Who answers a question to the whole team or to a group: its members
        who are not sitting out."""
        return [m for m in self.groups.get(target, self.council) if m not in self.benched]

    def is_group(self, target) -> bool:
        return target == "team" or target in self.groups


# The spoken controls that end a job the team is working on; anything else said
# to the team meanwhile is added to the job ("go to sleep" only quiets it)
JOB_CONTROLS = ("stop", "never mind", "new conversation")
# A question may be asked again from the start to take in words that carry it
# on, but only while nothing has been done yet. Claude Code says when it starts
# using a tool; for the others this many seconds of work stand in for that.
# Chosen, not measured.
RESTART_SECONDS = 3.0
# Said in front of the next question to someone whose work the user stopped
STOPPED_NOTE = ("(The user stopped your previous task on purpose before it finished. "
                "Do not resume or redo it unless this message asks for that.)")
# Seconds between the soft pulses while the team works on a job (an ordinary
# turn pulses every system.thinking_cue_every, 3). Chosen, not measured.
JOB_CUE_SECONDS = 8.0

_TEAM_WHO = re.compile(r"^(who is|who's|whos) (on|in) the team$|^who(?: is|'s|s)? here$|^who can i talk to$")
_TEAM_LEAVE = re.compile(r"^(?:remove|drop|take) (.+?) (?:from|off) the team$"
                         r"|^(?:ask|asks|asked|tell) (.+?) to leave(?: the team)?$")
_TEAM_JOIN = re.compile(r"^(?:add|invite|bring|ask|asks|asked|get|have) (.+?)"
                        r"(?: to join(?: the team| us| in)?| join(?: the team| us| in)?| to the team| onto the team| in)$")


_JOB_SKIP = re.compile(r"^(?:skip|drop|leave out|go on without|move on without|carry on without|continue without"
                       r"|don't wait for|do not wait for|stop waiting for) (.+)$")
_JOB_SKIP_SELF = ("skip", "skip it", "skip that", "skip your part", "leave it", "leave your part")


def job_skip_request(prompt: str, member=None):
    """Whose part of a job to stop waiting for: the name said ("skip Grok"),
    or `member` itself when it was told to skip its part ("Grok, skip it").
    None when the words ask for neither."""
    said = " ".join(re.sub(r"[^a-z0-9' ]", " ", (prompt or "").lower()).split())
    said = re.sub(r"^(please|can you|could you|just|okay|ok) ", "", said)
    said = re.sub(r" please$", "", said)
    if member and said in _JOB_SKIP_SELF:
        return member
    found = _JOB_SKIP.match(said) if len(said.split()) <= 8 else None
    if not found or found.group(1) in ("it", "that", "this", "them"):
        return None
    return found.group(1)


def team_request(prompt: str):
    """A spoken request about the team itself: ("who", ""), ("join", name),
    ("leave", name), or None for anything else."""
    said = " ".join(re.sub(r"[^a-z0-9' ]", " ", (prompt or "").lower()).split())
    said = re.sub(r"^(please|can you|could you|would you) ", "", said)
    said = re.sub(r" please$", "", said)
    if not said or len(said.split()) > 9:
        return None
    if _TEAM_WHO.match(said):
        return ("who", "")
    m = _TEAM_LEAVE.match(said)
    if m:
        return ("leave", m.group(1) or m.group(2))
    m = _TEAM_JOIN.match(said)
    if m:
        return ("join", m.group(1))
    return None


def job_settings(config: dict) -> dict:
    """The `council.together` block with its defaults filled in."""
    cfg = (config.get("council") or {}).get("together") or {}
    return {
        "enabled": bool(cfg.get("enabled", True)),
        "lead": str(cfg.get("lead") or "").strip().lower(),
        "rounds": max(1, int(cfg.get("rounds", 2))),
        "turn_seconds": max(30, int(cfg.get("turn_seconds", 1800))),
        "folder": cfg.get("folder") or None,
    }


def job_names(members_cfg: dict, keys) -> dict:
    """What each member is called out loud -> its key, to hear "with Grok leading"."""
    names = {}
    for key in keys:
        cfg = members_cfg.get(key) or {}
        for said in [cfg.get("name", key), key] + [bare_name(w) for w in cfg.get("wake_words") or []]:
            names.setdefault(str(said).lower(), key)
    return names


def job_members(keys, dispatcher, members_cfg: dict) -> list:
    """The members as a job's lead is told about them."""
    out = []
    for key in keys:
        adapter, cfg = dispatcher.adapters[key], members_cfg.get(key) or {}
        about = str(cfg.get("description") or adapter.target_id)
        if adapter.model:
            about += f", model {adapter.model}"
        files = not adapter.readonly and adapter.target_id not in ("guaardvark", "ollama")
        out.append(teamwork.Member(key=key, name=adapter.name, about=about, role=adapter.role, can_write=files,
                                   abilities=adapter.abilities, folder=adapter.workspace or ""))
    return out


def job_lead(named, answering, settings: dict, default_assistant: str) -> str:
    """Who leads: the member the user named, else the configured lead, else
    the default assistant, else the first member who can answer."""
    for key in (named, settings["lead"], default_assistant):
        if key and key in answering:
            return key
    return answering[0]


def run_job_text(config: dict, job: str, lead_name: str = "", rounds: Optional[int] = None,
                 group: str = "") -> int:
    """`mcbeak project "..."`: the team works on a job together, in text."""
    assistants_cfg = config.get("assistants") or {}
    dispatcher = AdapterDispatcher(assistants_cfg)
    council_cfg = config.get("council") or {}
    keys = [m for m in (council_cfg.get("members") or list(assistants_cfg)) if m in dispatcher.adapters]
    if group:
        found = (config.get("groups") or {}).get(f"group:{team.slug(group)}")
        if not found:
            print(f"There is no group called {group}.")
            return 1
        keys = [m for m in found["members"] if m in dispatcher.adapters]
    out = {m: dispatcher.adapters[m].unavailable() for m in keys}
    for key, reason in out.items():
        if reason:
            show_note(f"{dispatcher.adapters[key].name} sits this out: {reason}")
    keys = [m for m in keys if not out[m]]
    if not keys:
        print("Nobody on the team can answer right now. `mcbeak team` shows why.")
        return 1
    settings = job_settings(config)
    named = ""
    if lead_name:
        named = teamwork.find_member(lead_name, {m.key: m for m in job_members(keys, dispatcher, assistants_cfg)})
        if not named:
            print(f"There is no team member called {lead_name}. On the team: "
                  f"{', '.join(dispatcher.adapters[k].name for k in keys)}.")
            return 1
    lead = job_lead(named, keys, settings, str((config.get("system") or {}).get("default_assistant", "")))
    folder = teamwork.new_folder(job, settings["folder"])
    names = {k: dispatcher.adapters[k].name for k in keys}

    def ask(member, prompt):
        reply, _voice, _speaker = dispatcher.dispatch(member, prompt, timeout=settings["turn_seconds"], job=True)
        return reply, dispatcher.adapters[member].last_error

    def on_event(kind, **f):
        if kind == "started":
            show_note(f"{names[f['lead']]} leads. Board: {shown_path(folder)}")
        elif kind == "plan":
            for part in f["plan"]:
                role = f" ({part['role']})" if part["role"] else ""
                show_note(f"step {part['step']}: {names[part['member']]}{role}: {home_as_tilde(part['task'])}")
        elif kind == "working":
            show_note(f"{names[f['member']]} is working ({f['role'] or 'a part'})")
        elif kind == "failed":
            show_note(f"{names[f['member']]} could not do its part: {f['reason']}")

    job_run = teamwork.Project(
        job, job_members(keys, dispatcher, assistants_cfg), lead, ask,
        lambda member, text: show_reply(names.get(member, app_name(config)), text),
        folder=folder, max_rounds=rounds or settings["rounds"], on_event=on_event)
    try:
        board = job_run.run()
    finally:
        for adapter in dispatcher.members():
            adapter.close()
    if not board.finished:
        return 1
    print(f"\n{home_as_tilde(board.result)}\n")
    show_note(f"Result: {shown_path(folder / 'result.md')}   Everything: {shown_path(folder / 'board.md')}")
    return 0


def shown_path(path) -> str:
    """A path with the home folder as ~, for a screen someone else may see."""
    text, home = str(path), str(Path.home())
    return "~" + text[len(home):] if text == home or text.startswith(home + os.sep) else text


def home_as_tilde(text: str) -> str:
    """Text with every path under the home folder written from ~."""
    return re.sub(re.escape(str(Path.home())) + r"(?=/|\b)", "~", text or "")


def spoken_list(items) -> str:
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1] if items else "nobody"


def print_banner(config: dict, roster: Roster, default_assistant: str):
    """Who answers to what, in which voice and with which permissions."""
    adapters = roster.dispatcher.adapters
    rows = []
    for key, a in roster.members.items():
        adapter = adapters.get(key)
        if adapter is None:
            continue
        voice = str(a.get("voice", "")).replace("en_US-", "").replace(".onnx", "")
        if a.get("voice_speaker"):
            voice += f" #{a['voice_speaker']}"
        if not getattr(adapter, "cli_binary", None) and adapter.target_id != "guaardvark":
            mode = "talks only (no tools)"
        elif adapter.readonly and not adapter.capabilities["readonly"]:
            mode = "off (cannot be read-only)"
        else:
            mode = "read-only" if adapter.readonly else "full"
        if key in roster.benched:
            mode = f"sitting out: {roster.benched[key]}"
        goes_to = adapter.name if adapter.name.lower().startswith(adapter.target_id) else f"{adapter.name} ({adapter.target_id})"
        rows.append((f'"{bare_name((a.get("wake_words") or [key])[0])} ..."', goes_to, voice, mode))
    coordinator = app_name(config) if config.get("coordinator_wake_words") else ""
    default_name = adapters[default_assistant].name if default_assistant in adapters else default_assistant
    width = max([len(r[0]) for r in rows] + [len(roster.names[k]) + 10 for k in roster.groups] + [17]) + 3
    wide = max([len(r[1]) for r in rows] + [13]) + 3
    print(f"\n  {app_name(config)}  ·  listening\n")
    print(f"  {'Say':<{width}}{'Goes to':<{wide}}{'Voice':<22}Permissions")
    for say, name, voice, mode in rows:
        print(f"  {say:<{width}}{name:<{wide}}{voice:<22}{mode}")
    if coordinator:
        print(f'  {chr(34) + coordinator + " ..." + chr(34):<{width}}the last assistant you used (first: {default_name})')
    print(f'  {chr(34) + "Hey team ..." + chr(34):<{width}}everyone, in turn')
    for key, members in roster.groups.items():
        print(f'  {chr(34) + "Hey " + roster.names[key] + " ..." + chr(34):<{width}}'
              f'{spoken_list(roster.names[m] for m in members)}')
    for note in config.get("team_notes") or []:
        print(f"  {note}")
    print("\n  Keep talking for 30 s without a name. Talk over a reply to quiet it.")
    print("  Pausing mid-sentence is fine: carry on within a few seconds and it joins up.")
    print("  What you say while someone works never stops the work: Claude Code takes it in mid-task,")
    print("  the others get it next.")
    print('  To stop the work: say "stop", press Esc here, or run `mcbeak --interrupt`.')
    print('  Also: "go to sleep", "never mind", "new conversation", "repeat that".')
    asker = coordinator or "Hey team"
    print(f'  Team: "{asker}, who is on the team?", "{asker}, ask Grok to join", or `mcbeak team` in a terminal.')
    if job_settings(config)["enabled"]:
        print('  Jobs: "Hey team, work together to ..." (add "with Grok leading" to pick who leads).')
    print(f"  Ctrl+C or Ctrl+Z quits. Log: {log_path()}\n")


def run_voice_daemon(config: dict, use_tmux: bool = False, config_path: str = "config.yaml",
                     status_port: Optional[int] = None):
    """Main continuous voice processing loop."""
    audio_cfg = config.get("audio", {})
    stt_cfg = config.get("stt", {})
    tts_cfg = config.get("tts", {})
    system_cfg = config.get("system", {})

    validate_config(config)
    start_file_log()
    logging.getLogger().setLevel(
        getattr(logging, str(system_cfg.get("log_level", "INFO")).upper(), logging.INFO)
    )

    # Answers from the first moment, so a host waiting on it sees "starting"
    # while the models load
    live = {"status": "starting", "roster": None, "recorder": None, "state": None, "tts": None,
            "conversation": None, "interrupt": None, "listen": None, "attend": None, "paused": False}
    # The conversation as it happens, for a screen (core/live_feed.py); memory only
    live_feed = LiveFeed()
    if status_port is not None:
        def status_state():
            roster, recorder = live["roster"], live["recorder"]
            return {
                "status": live["status"],
                "listening": bool(recorder and recorder.listening),
                "team": [a.get("name", k) for k, a in roster.members.items()] if roster else [],
            }

        def live_state(since: int):
            roster, recorder, state, voice = live["roster"], live["recorder"], live["state"], live["tts"]
            talk = live["conversation"]
            doing = live_feed.members()
            members = []
            for key, a in (roster.members.items() if roster else ()):
                now = doing.get(key) or {}
                members.append({
                    "key": key, "name": a.get("name", key), "kind": team.kind_of(key, a),
                    "state": now.get("state", "idle"), "text": now.get("text", ""),
                    "saying": now.get("saying", ""), "since": now.get("since"),
                    "sitting_out": roster.benched.get(key) or "",
                })
            attention = None
            if state and state.active_assistant and state.is_in_active_window():
                target = state.active_assistant
                left = None if state.busy else max(
                    0.0, state.active_timeout_seconds - (time.monotonic() - state.last_interaction_time))
                attention = {"target": target, "name": "Team" if target == "team" else roster.names.get(target, target),
                             "seconds_left": left}
            return {
                "status": live["status"], "started": live_feed.started, "seq": live_feed.seq, "now": time.time(),
                "turn": live_feed.turn,
                "name": app_name(config),
                "microphone": {"open": bool(recorder and recorder.listening),
                               # closed on purpose with Stop listening; the listener and its work carry on
                               "paused": bool(live.get("paused")),
                               "hearing": bool(recorder and recorder.hearing),
                               "levels": [round(v, 4) for v in recorder.recent_levels] if recorder else []},
                "attention": attention,
                "speaking": bool(voice and voice.is_playing),
                "members": members,
                "groups": [roster.names[k] for k in roster.groups] if roster else [],
                # Questions waiting their place behind the turn under way
                "queue": [{"turn": c.id, "target": c.target,
                           "name": "Team" if c.target == "team" else roster.names.get(c.target, c.target),
                           "text": c.prompt}
                          for c in (talk.queued() if talk and roster else []) if c.prompt],
                "events": live_feed.since(since),
            }
        try:
            bound = StatusServer(status_port, status_state, live_state,
                                 interrupt=lambda: bool(live["interrupt"] and live["interrupt"]("the Stop button")),
                                 listen=lambda on: bool(live["listen"] and live["listen"](on)),
                                 attend=lambda target: live["attend"](target) if live["attend"] else {}).start()
            logger.info(f"Status endpoint on http://127.0.0.1:{bound}/health")
        except OSError as err:
            logger.error(f"Status port {status_port} could not be opened ({err}); listening without it")

    # 1. Initialize Core Engines
    logger.info(f"Starting {app_name(config)}...")
    state_mgr = StateManager(
        active_timeout_seconds=system_cfg.get("active_timeout_seconds", 30.0),
        default_assistant=system_cfg.get("default_assistant", "claude")
    )
    live["state"] = state_mgr
    council_cfg = config.get("council", {}) or {}
    sessions = None
    if system_cfg.get("remember_conversations", True) and not use_tmux:
        sessions = SessionStore(max_age_hours=float(system_cfg.get("remember_hours", 72)))
    roster = Roster(config, sessions, warm=not use_tmux)
    live["roster"] = roster
    display_names = roster.names
    # The kinds of assistant config.yaml describes, to recognise a spoken
    # "ask Grok to join" (with the same mishearings the wake words allow for)
    kind_matcher = MultiTargetWakeWordMatcher(config_assistants=load_config(config_path).get("assistants") or {})
    stt = STTEngine(
        model_size=stt_cfg.get("model_size", "tiny.en"),
        device=stt_cfg.get("device", "auto"),
        compute_type=stt_cfg.get("compute_type", "int8"),
        beam_size=stt_cfg.get("beam_size", 5),
        vad_filter=stt_cfg.get("vad_filter", True),
        hint_words=hint_words(config),
        language=stt_cfg.get("language", "en"),
        lead_in=whisper_lead_in(config),
    )
    stt.load_model()
    # A second, smaller model listens again only when the main one heard no
    # assistant name (large-v3-turbo sometimes drops a short leading "Claude,")
    name_stt = None
    if stt_cfg.get("name_check_model") and stt_cfg.get("name_check_model") != stt_cfg.get("model_size"):
        name_stt = STTEngine(
            model_size=stt_cfg["name_check_model"],
            device=stt_cfg.get("device", "auto"),
            compute_type=stt_cfg.get("compute_type", "int8"),
            beam_size=stt_cfg.get("beam_size", 5),
            vad_filter=stt_cfg.get("vad_filter", True),
            hint_words=hint_words(config),
            language=stt_cfg.get("language", "en"),
            lead_in=whisper_lead_in(config),
        )
        name_stt.load_model()

    tts = TTSEngine(
        models_dir=tts_cfg.get("models_dir", "models/piper"),
        playback_speed=float(tts_cfg.get("playback_speed", 1.0)),
        extra_model_dirs=tts_cfg.get("extra_model_dirs") or [],
    )
    live["tts"] = tts
    dispatcher = roster.dispatcher
    # Load every voice now (Kokoro's model and phonemizer took ~0.7 s on first
    # use), so the first reply is not slower than the rest
    def load_voices(adapters):
        for adapter in adapters:
            try:
                voice = tts.get_or_load_voice(adapter.voice_file)
                if str(adapter.voice_file).startswith("kokoro:"):
                    list(voice.synthesize("Ready."))
            except Exception as err:
                logger.warning(f"Voice {adapter.voice_file} for {adapter.name} failed to load: {err}")
    load_voices(dispatcher.members())
    conversation = Conversation(state_mgr, tts, dispatcher, feed=live_feed)
    live["conversation"] = conversation
    # The quiet check-in's state (check_in_if_quiet, below): when anything last
    # happened, whether this quiet stretch was checked in on, and "go to sleep"
    quiet = {"at": time.monotonic(), "checked": False, "asleep": False}

    def interrupt_all(how: str) -> bool:
        """Stop whoever is working and drop the questions waiting: the Escape
        key, the page's Stop button and `mcbeak --interrupt` all come here."""
        stopped = conversation.interrupt()
        if stopped:
            logger.info(f"Interrupted by {how}")
            show_note(f"stopped by {how}")
            live_feed.emit("stopped", how=how)
        return stopped
    live["interrupt"] = interrupt_all
    # Members whose work was stopped on purpose and who have not been asked anything since
    stopped_members = set()

    def stop_note(member: str) -> str:
        """STOPPED_NOTE once for a member whose work the user stopped, else ""."""
        for stopped in conversation.take_stopped():
            stopped_members.update(roster.answering(stopped) if roster.is_group(stopped) else [stopped])
        if member in stopped_members:
            stopped_members.discard(member)
            return STOPPED_NOTE + "\n\n"
        return ""
    # tmux treats "." and ":" as target separators, so the session name is letters, digits and dashes
    tmux = TmuxBridge(session_name=re.sub(r"[^a-z0-9]+", "-", app_name(config).lower()).strip("-") or "voice-cockpit")
    # A question about the team itself waiting for a spoken yes: (asked at, action, name, kind)
    team_ask = {}
    shared_turns = int(system_cfg.get("shared_transcript_turns", 6))
    together = job_settings(config)
    # Member -> seconds its last team answer took, to order a team that answers in turn
    pace = {}
    continuation_s = float(audio_cfg.get("continuation_seconds", 4.0))
    # Actions an assistant was held back from, waiting for a spoken yes
    held = approval.HeldActions()
    # Start speaking a reply's first sentence while the rest is still being written
    speak_early = bool(system_cfg.get("speak_early", True))
    # How many sentences of a reply are read out; 0 reads all of it
    spoken_sentences = max(0, int(system_cfg.get("spoken_sentences", 3)))
    # Tone of voice from the audio, read alongside transcription (core/emotion.py)
    emotion_cfg = config.get("emotion") or {}
    tone_detector, tone_pool = None, None
    if emotion_cfg.get("enabled"):
        from concurrent.futures import ThreadPoolExecutor
        from core import emotion
        try:
            tone_detector = emotion.load(PROJECT_ROOT / "models" / "emotion", float(emotion_cfg.get("threshold", 0.8)))
            tone_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tone")
        except Exception as err:
            logger.error(f"Tone model failed to load ({err}); tone of voice is off")

    def show_live_reply(member: str, reply: str, context=None):
        """A reply on the terminal and on the live feed."""
        show_reply(display_names.get(member, member), reply)
        live_feed.emit("reply", member=member, name=display_names.get(member, member), text=reply.strip(),
                       turn=context.id if context else None,
                       seconds=context.answered.get(member) if context else None)

    # Counts the replies given with the speaker's name in front, to vary how the name is said
    announced = itertools.count()

    def steps_for(member: str, context):
        """What `member` reports doing in this turn, for the terminal panel."""
        name = display_names.get(member, member)
        return lambda kind, text: live_feed.emit("step", member=member, name=name, kind=kind, text=text,
                                                 turn=context.id)

    def speak_reply(member: str, reply: str, voice_file: str, speaker_id: int, announce: bool = False, context=None):
        if context and context.cancelled.is_set():
            return
        show_live_reply(member, reply, context)
        spoken = extract_speakable_text(reply, spoken_sentences)
        if announce:
            spoken = with_lead_in(display_names.get(member, member), spoken, next(announced))
        logger.info(f"Speaking ({member}): {spoken!r}")
        conversation.speak(spoken, voice_file, speaker_id, context, who=member)

    if use_tmux:
        if tmux.is_available:
            tmux.create_cockpit_session(dispatcher.adapters)
            conversation.on_cancel = tmux.interrupt
            conversation.on_reset = tmux.reset
            print(f"\n💻 Tmux Cockpit session created. Attach with: tmux attach -t {tmux.session_name}\n")
        else:
            logger.warning("tmux not available, running in headless mode.")
            use_tmux = False

    def say(text: str, target=None):
        """Something the app itself says, in the voice of the assistant in use."""
        adapter = dispatcher.adapters.get(target) or dispatcher.adapters.get(state_mgr.default_assistant) \
            or dispatcher.members()[0]
        show_reply(app_name(config), text)
        live_feed.emit("reply", member="", name=app_name(config), text=text, turn=None, seconds=None)
        logger.info(f"Speaking ({app_name(config)}): {text!r}")
        conversation.submit(TurnContext(), lambda ctx: conversation.speak(
            text, adapter.voice_file, adapter.voice_speaker, ctx))

    def team_by_voice(prompt: str, target) -> bool:
        """Handle "who is on the team", "ask Grok to join", "ask Grok to leave"
        and the yes or no that follows. True when the words were about the team."""
        if team_ask and time.monotonic() - team_ask["at"] <= approval.OPEN_SECONDS:
            said = approval.answer(prompt)
            ask = dict(team_ask)
            team_ask.clear()
            if said is not None:
                show_you(app_name(config), prompt)
                if said is False:
                    say("Okay, the team stays as it is.", target)
                    return True
                try:
                    raw = load_config(config_path)
                    if ask["action"] == "join":
                        team.add_member(raw, ask["name"], ask["kind"])
                    else:
                        team.remove_member(raw, ask["name"])
                    logger.info(f"Team changed by voice: {ask['action']} {ask['name']}")
                except team.TeamError as err:
                    say(str(err), target)
                return True   # the reload below announces who joined or left
        team_ask.clear()
        request = team_request(prompt)
        if request is None:
            return False
        action, who = request
        show_you(app_name(config), prompt)
        if action == "who":
            on = [display_names[k] for k in roster.members if k not in roster.benched]
            out = [display_names[k] for k in roster.members if k in roster.benched]
            text = f"On the team: {spoken_list(on)}."
            if out:
                text += f" Sitting out: {spoken_list(out)}."
            say(text, target)
            return True
        if action == "leave":
            found = roster.matcher.match(who)
            key = found.target if found.detected and found.target in roster.members else None
            if key is None:
                say(f"I did not catch who should leave. On the team: {spoken_list(display_names[k] for k in roster.members)}.", target)
                return True
            name = display_names[key]
            team_ask.update(at=time.monotonic(), action="leave", name=name, kind="")
            say(f"Take {name} off the team?", target)
            return True
        found = kind_matcher.match(who)
        kinds = team.templates(load_config(config_path))
        entry = next((e for k, (tk, e) in kinds.items() if found.detected and tk == found.target), None)
        if entry is None:
            say("By voice I can add " + spoken_list(e.get("name", k) for k, (_, e) in kinds.items())
                + ". For anyone else, use mcbeak team add in a terminal.", target)
            return True
        kind = team.kind_of(found.target, entry)
        name = entry.get("name") or found.target.title()
        if found.target in roster.members:
            say(f"{name} is already on the team.", target)
            return True
        team_ask.update(at=time.monotonic(), action="join", name=name, kind=kind)
        where = "What you say to it goes to its maker's servers. " if kind in team.CLOUD_KINDS else ""
        say(f"Add {name} to the team? {where}Say yes or no.", target)
        return True

    def run_job(context, target, job, named_lead, stop_cue):
        """The team (or a group) works on one job together: core/project.py."""
        cue_wanted = system_cfg.get("sound_cues", True) and system_cfg.get("thinking_cue", True)
        answering = roster.answering(target)
        if not answering:
            say("Nobody on the team can answer right now. Say who is on the team to hear why.")
            return
        lead = job_lead(named_lead, answering, together, state_mgr.default_assistant)
        folder = teamwork.new_folder(job, together["folder"])
        logger.info(f"Team job started: lead {lead}, members {answering}, board {folder}")

        # Member -> the part it is working on, so one member can be skipped
        # while the others carry on
        parts = {}

        def ask(member, prompt):
            live_feed.thinking(context.id, member)
            parts[member] = part = PartContext(context)
            try:
                reply, _voice, _speaker = dispatcher.dispatch(member, prompt, context=part,
                                                              timeout=together["turn_seconds"], job=True)
            finally:
                parts.pop(member, None)
            live_feed.idle(context.id, member)
            return reply, dispatcher.adapters[member].last_error

        def skip_part(member):
            part = parts.get(member)
            if part is not None:
                part.cancel()

        def speak(member, text):
            adapter = dispatcher.adapters.get(member)
            if adapter is not None:
                speak_reply(member, text, adapter.voice_file, adapter.voice_speaker, announce=True, context=context)
                return
            adapter = dispatcher.adapters.get(state_mgr.default_assistant) or dispatcher.members()[0]
            show_reply(app_name(config), text)
            live_feed.emit("reply", member="", name=app_name(config), text=text, turn=context.id, seconds=None)
            logger.info(f"Speaking ({app_name(config)}): {text!r}")
            conversation.speak(text, adapter.voice_file, adapter.voice_speaker, context)

        # After the plan the pulse slows down but does not stop: one part can
        # take minutes, and silence that long sounds like a dead microphone
        slow_cue = [lambda: None]

        def on_event(kind, **f):
            if kind == "plan" and not f.get("again"):
                stop_cue()
                if cue_wanted:
                    slow_cue[0] = start_thinking_cue(tts, context, JOB_CUE_SECONDS)
            elif kind == "finished":
                stop_cue()
                slow_cue[0]()
            member = f.get("member") or f.get("lead") or ""
            shown = dict(f, name=display_names.get(member, member), folder=shown_path(folder),
                         lead=running.board.lead, lead_name=display_names.get(running.board.lead, ""))
            if "plan" in shown:
                shown["plan"] = [dict(p, name=display_names.get(p["member"], p["member"]), task=home_as_tilde(p["task"]))
                                 for p in shown["plan"]]
            # What the page shows: paths with the home folder as ~, and a very
            # long piece cut (the board always has all of it)
            for text in ("task", "work", "result", "spoken", "text"):
                if isinstance(shown.get(text), str):
                    shown[text] = home_as_tilde(shown[text])
                    if len(shown[text]) > 8000:
                        shown[text] = shown[text][:8000].rstrip() + "\n[cut here; the board has the rest]"
            live_feed.emit("job", stage=kind, turn=context.id, **shown)
            if kind == "plan":
                for part in shown["plan"]:
                    role = f" ({part['role']})" if part["role"] else ""
                    show_note(f"step {part['step']}: {part['name']}{role}: {part['task']}")
            elif kind == "handed_in":
                conversation.record_turn(f["member"], job, f["spoken"], context)
            elif kind == "failed":
                show_note(f"{shown['name']} could not do its part: {f['reason']}")
            elif kind == "note":
                show_note(f"added to the job: {f['text']}")
            elif kind == "finished":
                conversation.record_turn(f["lead"], job, f["spoken"], context)
                show_note(f"Result: {shown_path(folder / 'result.md')}")

        # A member that fails its part is not made to sit out team questions:
        # running out of steps on a long part says nothing about a spoken answer
        running = teamwork.Project(job, job_members(answering, dispatcher, roster.members), lead, ask, speak,
                                   folder=folder, context=context, max_rounds=together["rounds"],
                                   on_event=on_event, on_skip=skip_part,
                                   on_failed=lambda member, reason: logger.warning(f"{member} failed on the job: {reason}"))
        conversation.job = running
        try:
            board = running.run()
        finally:
            conversation.job = None
            slow_cue[0]()
        logger.info(f"Team job {'finished' if board.finished else 'stopped before it finished'}: {folder}")

    keep_unaddressed = bool(system_cfg.get("log_unaddressed_speech", False))
    # A name on its own gets a reply; False goes back to a chime and a silent wait
    reply_to_name = bool(system_cfg.get("reply_to_name", True))

    # Silence asked for after a name on its own before it is passed on. With the
    # 0.6 s pause that ends a finished-sounding turn, the name is followed by about
    # 1.5 s of quiet. Chosen, not measured: long enough that "Hey Grok ... what
    # time is it" goes as one question, short enough that a greeting is not slow.
    name_grace_s = 0.8

    def called(target) -> str:
        """What a name on its own is passed on as: "Hey Grok.", "Hey team." """
        if target == "team":
            return "Hey team."
        if target in roster.groups:
            return f"Hey {display_names[target]}."
        words = (roster.members.get(target) or {}).get("wake_words") or [display_names.get(target, target)]
        return f"Hey {bare_name(words[0])}."

    def report_if_unheard(target, shown_name):
        """After a name on its own, say so when the follow-up window passes
        with nothing captured, with what the microphone did hear: a silent
        room and a microphone that stopped delivering look the same otherwise."""
        woke_at = time.monotonic()
        recorder.reset_levels()

        def check():
            if (recorder.last_captured_at or 0.0) > woke_at:
                return
            loudest, voice = recorder.levels()
            logger.info(f"{target}: nothing heard in the {state_mgr.active_timeout_seconds:g}s after its name "
                        f"(loudest sound {loudest:.3f}, speech detector peak {voice:.2f})")
            show_note(f"{shown_name} heard no question and stopped listening")

        timer = threading.Timer(float(state_mgr.active_timeout_seconds) + 1.0, check)
        timer.daemon = True
        timer.start()

    # 2. Utterance Callback
    def on_utterance(audio_data):
        try:
            # Transcribe
            context = TurnContext(started_at=recorder.last_captured_at or time.monotonic())
            tone_future = tone_pool.submit(tone_detector.note, audio_data) if tone_detector else None
            text, dur = stt.transcribe(audio_data)
            context.timing("transcription")
            if not text or len(text.strip()) < 2 or is_whisper_hallucination(text):
                return

            # Check wake word & active context
            active_target = state_mgr.active_assistant if state_mgr.is_in_active_window() else None
            match = roster.matcher.match(text, active_target=active_target)
            text, match = second_opinion(text, match, audio_data, name_stt, roster.matcher, active_target)
            job = conversation.working_job()
            if job is not None and match.detected and match.matched_phrase == "[active_followup]" \
                    and Conversation.control_command(match.remainder) not in JOB_CONTROLS:
                # A job keeps the team busy for minutes; talk in the room during
                # it is for the team only when it is called by name
                match.detected = False

            if not match.detected:
                # Speech meant for no one (a phone call, people in the room) is
                # shown on screen but not written to the log file
                if keep_unaddressed:
                    logger.info(f"🎙️  Heard ({dur:.2f}s): \"{text}\"")
                else:
                    logger.info(f"Heard {len(text.split())} words with no name; not logged")
                show_note(f'heard, no name: "{text}"')
                live_feed.emit("unaddressed", words=len(text.split()))
                return

            logger.info(f"🎙️  Heard ({dur:.2f}s): \"{text}\"")

            target = state_mgr.get_routing_target(match.target)
            shown_name = "Team" if target == "team" else display_names.get(target, target)
            logger.info(f"🎯 Matched Target: [{target.upper()}] (Similarity: {match.similarity:.2f})")

            prompt = match.remainder.strip()
            if prompt and (is_whisper_hallucination(prompt) or len(prompt) < 3):
                logger.info(f"Ignoring clipped remainder: {prompt!r}")
                prompt = ""

            if job is not None and Conversation.control_command(prompt) not in JOB_CONTROLS + ("go to sleep",):
                # Said to the team while it works on a job: it goes on the board,
                # where members who have not started yet and the lead will see it
                skipping = job_skip_request(prompt, None if roster.is_group(target) else target)
                if skipping is not None:
                    # "Hey team, skip Grok": stop waiting for a member's part
                    found = roster.matcher.match(skipping) if isinstance(skipping, str) and skipping != target else None
                    who = target if skipping == target else (found.target if found and found.detected else None)
                    show_you(shown_name, prompt)
                    if who in roster.members and job.skip(who):
                        logger.info(f"Skipped by voice: {who}'s part of the job")
                    else:
                        busy = spoken_list(display_names.get(m, m) for m in job.working())
                        show_note(f"Nobody by that name is working on a part right now. Working: {busy}.")
                elif prompt:
                    if system_cfg.get("sound_cues", True) and not tts.is_playing:
                        tts.play_sound_cue("chime")
                    show_you(shown_name, prompt, "added to the job")
                    job.add_note(prompt, to="" if roster.is_group(target) else shown_name)
                else:
                    show_note(f"The team is working on a job ({job.stage}). Say \"{shown_name}, stop\" to end it.")
                return

            if prompt and not use_tmux and team_by_voice(prompt, target):
                return

            heard_over = recorder.last_speech_span if recorder is not None else None
            if Conversation.control_command(prompt) == "got it" and recorder is not None and recorder.barged_at \
                    and heard_over and heard_over[0] - 1.5 <= recorder.barged_at <= (heard_over[1] or time.monotonic()):
                # "Okay" said over a reply: the voice stops, nothing is asked, work carries on
                conversation.hush()
                logger.info(f"Quieted by {prompt!r} said over the reply; not asked")
                show_note(f'"{prompt}" (reply quieted)')
                live_feed.emit("control", name=shown_name, text=prompt)
                return
            if conversation.control(prompt, target):
                quiet["asleep"] = Conversation.control_command(prompt) == "go to sleep"
                held.drop(target)
                show_note(f'"{prompt}"')
                live_feed.emit("control", name=shown_name, text=prompt)
                return

            if system_cfg.get("sound_cues", True) and not state_mgr.busy and not tts.is_playing:
                tts.play_sound_cue("chime")

            if prompt and not roster.is_group(target) and rest_of_name(display_names.get(target, ""), prompt,
                                                                      (roster.members.get(target) or {}).get("wake_words")):
                # "Claude Code" heard as "Claude, coat": the name, not a question
                logger.info(f"{target}: {prompt!r} taken as the rest of its name")
                prompt = ""

            name_only = False
            working = conversation.busy_with() is not None or bool(conversation.queued())
            if not prompt and reply_to_name and not use_tmux and not held.pending(target) and not working:
                # A name on its own is passed on as a greeting, so whoever was
                # called answers. A question that follows within a few seconds
                # joins it below, as words after any pause do. (A canned spoken
                # "yes?" was tried first and ate that question as self-echo.)
                prompt, name_only = called(target), True
                logger.info(f"{target} called by name alone; passed on as {prompt!r}")

            if not prompt:
                # A name alone never stops work under way; it only turns the attention
                show_note(f"{shown_name} is listening" + (" (work under way carries on)" if working else ""))
                live_feed.emit("wake", target=target, name=shown_name)
                logger.info(f"{target} listening (30s follow-up window, no spoken ack)")
                report_if_unheard(target, shown_name)
                return

            def show_asked(how: str = ""):
                show_you(shown_name, prompt, how)
                live_feed.emit("ask", turn=context.id, target=target, name=shown_name, text=prompt, how=how,
                               members=roster.answering(target) if roster.is_group(target) else [target])

            # An answer to "Should it go ahead?" re-runs the held actions or drops
            # them; anything else is a new request and the question lapses
            approving = []
            if held.pending(target):
                said = approval.answer(prompt)
                actions = held.take(target)
                if said is False:
                    show_asked()
                    adapter = dispatcher.adapters.get(target)
                    show_live_reply(target, "Okay, I won't.")
                    logger.info(f"Speaking ({target}): \"Okay, I won't.\"")
                    conversation.submit(TurnContext(), lambda ctx: conversation.speak(
                        "Okay, I won't.", adapter.voice_file, adapter.voice_speaker, ctx))
                    return
                if said is True and actions:
                    approving = actions
                    logger.info(f"Approved by voice ({target}): {actions}")

            span = recorder.last_speech_span or (None, None)
            tone = ""
            if tone_future is not None:
                try:
                    tone = tone_future.result(timeout=2.0) or ""
                except Exception as err:
                    logger.warning(f"Tone check skipped: {err}")
            # Words for someone whose question is still waiting its place join that
            # question, so several things said while work is under way arrive as one
            if not use_tmux and not approving and not name_only:
                joined = conversation.add_to_waiting(target, prompt, span[1])
                if joined is not None:
                    logger.info(f"Added to the question waiting for {target}")
                    show_you(shown_name, prompt, "added to the waiting question")
                    live_feed.emit("ask", turn=joined.id, target=target, name=shown_name, text=prompt,
                                   how="added to the waiting question",
                                   members=roster.answering(target) if roster.is_group(target) else [target])
                    return
                # Words for someone already at work on a question go straight to it
                # when it can take them mid-turn (Claude's kept process): it reads
                # them at its next step instead of after the whole task
                ahead = conversation.busy_with()
                adapter = dispatcher.adapters.get(target)
                if ahead is not None and ahead.target == target and not conversation.queued() \
                        and not ahead.cancelled.is_set() and hasattr(adapter, "add_to_turn") \
                        and adapter.add_to_turn(prompt):
                    ahead.prompt = f"{ahead.prompt} {prompt}"
                    if ahead.hushed.is_set():
                        # Talking over the reply quieted it; what is written in answer
                        # to these words is spoken, not what they were said over
                        feed_ahead = getattr(ahead, "speech_feed", None)
                        if feed_ahead is not None:
                            feed_ahead.skip_ready()
                        ahead.resume_speech = True
                        ahead.hushed.clear()
                    logger.info(f"Added to the work under way for {target}")
                    show_you(shown_name, prompt, "added to the work under way")
                    live_feed.emit("ask", turn=ahead.id, target=target, name=shown_name, text=prompt,
                                   how="added to the work under way", members=[target])
                    return
            # Words that carry on the last question join it: they began within a few
            # seconds of its last word and before the reply had been spoken in full (a
            # pause, not a new question). The question is then asked again whole.
            earlier, how = None, ""
            if not use_tmux and not approving:
                earlier = conversation.continuation_of(target, span[0], continuation_s)
                if earlier is not None and not conversation.may_restart(earlier, RESTART_SECONDS):
                    # It is already running a command or reading files: that work
                    # is not thrown away for more words; they are asked next
                    logger.info(f"{target} is already at work on the last question; the rest waits its turn")
                    earlier = None
            if earlier is not None and earlier.prompt:
                prompt = f"{earlier.prompt} {prompt}"
                how = "carried on after a pause"
                logger.info(f"Joining with the previous question for {target} ({how})")
                name_only = False
            elif not name_only:
                ahead = conversation.busy_with()
                if ahead is not None or conversation.queued():
                    # Nothing said stops work under way; this waits its place
                    how = "waits its turn"
                    logger.info(f"Queued for {target}: a turn is under way")
            context.joinable = not approving
            if not name_only:
                show_asked(", ".join(x for x in (how, tone) if x))

            def execute_turn(context):
                prompt = context.prompt   # with anything added while it waited
                if name_only:
                    # More words right after the name are the question itself:
                    # leave this turn unsent and let them arrive as one question
                    until = time.monotonic() + name_grace_s
                    while time.monotonic() < until and not context.cancelled.is_set():
                        if recorder.hearing:
                            logger.info(f"{target}: more speech after the name; waiting for the question")
                            live_feed.emit("wake", target=target, name=shown_name)
                            context.cancel()
                            return
                        time.sleep(0.05)
                    if context.cancelled.is_set():
                        return
                    show_asked(tone)
                # Soft pulse while the assistant works (first after 1.5 s), so a long
                # wait does not sound like a dead microphone
                cue_on = system_cfg.get("sound_cues", True) and system_cfg.get("thinking_cue", True) and not use_tmux
                stop_cue = (start_thinking_cue(tts, context, float(system_cfg.get("thinking_cue_every", 3.0)))
                            if cue_on else (lambda: None))
                try:
                    asked = None
                    if roster.is_group(target) and together["enabled"] and not use_tmux:
                        asked = teamwork.request(prompt, job_names(roster.members, roster.answering(target)))
                    if asked:
                        run_job(context, target, asked[0], asked[1], stop_cue)
                    elif roster.is_group(target):
                        def transcript_for(member):
                            return state_mgr.recent_transcript(shared_turns, exclude_assistant=member, names=display_names)

                        # member -> "failed", or whether its reply was kept (False: the turn was cancelled)
                        outcome = {}

                        def on_answer(member, result):
                            failed = getattr(dispatcher.adapters.get(member), "last_error", None)
                            if failed:
                                # Said once; after that it sits out team questions until
                                # it answers when spoken to directly
                                roster.benched[member] = failed
                                logger.warning(f"{member} sits out team questions: {failed}")
                                outcome[member] = "failed"
                            else:
                                outcome[member] = conversation.record_turn(member, prompt, result[0], context)

                        def on_reply(member, reply, voice_file, speaker_id):
                            stop_cue()
                            if context.cancelled.is_set():
                                return
                            if member not in outcome:
                                on_answer(member, (reply, voice_file, speaker_id))
                            if outcome[member] == "failed":
                                speak_reply(member, f"{display_names.get(member, member)} could not answer and will "
                                            "sit out team questions until you speak to it directly.",
                                            voice_file, speaker_id, context=context)
                            elif outcome[member]:
                                speak_reply(member, reply, voice_file, speaker_id, announce=True, context=context)

                        def ask_member(member, full, context=context):
                            live_feed.thinking(context.id, member)
                            asked_at = time.monotonic()
                            result = dispatcher.dispatch(
                                member, stop_note(member) + full, context=context,
                                on_text=lambda piece: live_feed.typing(context.id, member, piece or ""),
                                on_step=steps_for(member, context))
                            context.note_answer(member)
                            if not context.cancelled.is_set():
                                pace[member] = time.monotonic() - asked_at
                            live_feed.ready(context.id, member, result[0])
                            return result

                        answering = roster.answering(target)
                        if not answering:
                            say("Nobody on the team can answer right now. Say who is on the team to hear why.")
                            return
                        in_parallel = bool(council_cfg.get("parallel", True))
                        if not in_parallel:
                            # Whoever answered fastest last time goes first, so the
                            # first voice comes as soon as it does when all are asked at once
                            answering = sorted(answering, key=lambda m: pace.get(m, float("inf")))
                        run_council(
                            prompt, answering, display_names, ask_member, transcript_for,
                            parallel=in_parallel, context=context,
                            reply_order=council_cfg.get("reply_order", "completion"), on_reply=on_reply,
                            tone=tone, roles={m: dispatcher.adapters[m].role for m in answering},
                            on_answer=on_answer,
                        )
                    elif use_tmux:
                        sent = tmux.send_prompt(target, prompt)
                        adapter = dispatcher.adapters[target]
                        ack = f"Command sent to {target}." if sent else f"Could not send command to {target}."
                        conversation.speak(ack, adapter.voice_file, adapter.voice_speaker, context)
                    else:
                        transcript = state_mgr.recent_transcript(shared_turns, exclude_assistant=target, names=display_names)
                        adapter = dispatcher.adapters.get(target)
                        full_prompt = build_prompt(prompt, target, display_names.get(target, target), transcript,
                                                   list(display_names.values()), tone=tone,
                                                   hint=not getattr(adapter, "spoken_system", False),
                                                   role=getattr(adapter, "role", ""))
                        if approving and adapter is not None:
                            adapter.approve_next = approving
                        live_feed.thinking(context.id, target)
                        streams = getattr(adapter, "streams", False)
                        feed, live = None, {}

                        def on_text(piece):
                            live_feed.typing(context.id, target, piece or "")

                        def finish_speech():
                            # The log's only copy of a reply that was spoken as it arrived
                            live.pop("speech").join()
                            if feed.delivered:
                                cut = ", interrupted" if context.cancelled.is_set() else ""
                                logger.info(f"Spoke ({target}) as the reply arrived{cut}: {feed.delivered!r}")
                        def start_speech():
                            """Speak the feed from here on: first when a sentence is ready, and
                            again after words added mid-turn ended a quieted speaker."""
                            if context.cancelled.is_set() or context.hushed.is_set() or not feed.unspoken:
                                return
                            speech = live.get("speech")
                            if speech is not None:
                                if not getattr(context, "resume_speech", False) or speech.is_alive():
                                    return
                                speech.join()
                                context.resume_speech = False
                            stop_cue()
                            logger.info(f"Speaking ({target}) as the reply arrives")
                            live["speech"] = threading.Thread(
                                target=conversation.speak_stream, name="reply-speech", daemon=True,
                                args=(feed, adapter.voice_file, adapter.voice_speaker, context),
                                kwargs={"who": target})
                            live["speech"].start()
                        if speak_early and streams:
                            feed = SentenceFeed(max_sentences=spoken_sentences)
                            context.speech_feed = feed

                            def on_text(piece):
                                live_feed.typing(context.id, target, piece or "")
                                if piece is None:
                                    feed.mute()
                                    return
                                if feed.add(piece):
                                    start_speech()
                        response, voice_file, speaker_id = dispatcher.dispatch(
                            target, stop_note(target) + full_prompt, context=context,
                            on_text=on_text if streams else None, on_step=steps_for(target, context))
                        context.note_answer(target)
                        live_feed.ready(context.id, target, response)
                        stop_cue()
                        if feed:
                            feed.close()
                            start_speech()   # the last sentence, or the first after words were added
                        if adapter is not None and not adapter.last_error and not context.cancelled.is_set():
                            roster.benched.pop(target, None)
                        waiting = list(getattr(adapter, "last_held", None) or [])
                        if waiting and not context.cancelled.is_set():
                            if feed:
                                feed.mute()
                            if "speech" in live:
                                finish_speech()
                            held.hold(target, waiting)
                            logger.info(f"Held for a spoken yes ({target}): {waiting}")
                            for action in waiting:
                                show_note(f"held for your yes: {action['tool']} {action['detail']}")
                            what = approval.describe(waiting, getattr(adapter, "confirm_first", []))
                            response = f"{display_names.get(target, target)} wants to {what}. Should it go ahead?"
                        if "speech" in live:
                            # Already being spoken: show it, keep the turn, wait for the voice
                            if conversation.record_turn(target, prompt, response, context):
                                show_live_reply(target, response, context)
                            finish_speech()
                        elif conversation.record_turn(target, prompt, response, context):
                            speak_reply(target, response, voice_file, speaker_id, context=context)
                except Exception:
                    logger.exception("Error executing turn %s", context.id)
                finally:
                    stop_cue()

            quiet["asleep"] = False
            conversation.submit(context, execute_turn, target=target, prompt=prompt, spoken_until=span[1],
                                replaces=earlier)

        except Exception as err:
            logger.error(f"Error handling voice utterance: {err}", exc_info=True)

    # 3. Start Continuous Recording
    turn_detector = None
    if audio_cfg.get("turn_detection", True):
        from core import turn_detector as td
        try:
            turn_detector = td.load(PROJECT_ROOT / "models" / "smart-turn")
        except Exception as err:
            logger.error(f"End-of-turn model failed to load ({err}); using silence timing only")
    from core import speech_gate
    silence_threshold = float(audio_cfg.get("silence_threshold", 0.015))
    recorder = AudioRecorder(
        speech_gate=speech_gate.load(audio_cfg.get("vad", "silero"), silence_threshold,
                                     float(audio_cfg.get("vad_threshold", 0.5))),
        echo_guard=speech_gate.EchoGuard(silence_threshold, float(audio_cfg.get("echo_margin", 2.0)),
                                         tts.recent_output_level),
        sample_rate=audio_cfg.get("sample_rate", 16000),
        channels=audio_cfg.get("channels", 1),
        silence_threshold=audio_cfg.get("silence_threshold", 0.015),
        silence_duration_ms=audio_cfg.get("silence_duration_ms", 1800),
        min_speech_duration_ms=audio_cfg.get("min_speech_duration_ms", 400),
        max_utterance_seconds=audio_cfg.get("max_utterance_seconds", 30),
        max_queue_age_seconds=float(audio_cfg.get("max_queue_age_seconds", 8.0)),
        preroll_ms=int(audio_cfg.get("preroll_ms", 500)),
        on_utterance_ready=on_utterance,
        on_barge_in=conversation.barge_in,
        tts_engine=tts,
        barge_in_enabled=audio_cfg.get("barge_in_enabled", True),
        turn_detector=turn_detector,
        turn_check_ms=int(audio_cfg.get("turn_check_ms", 500)),
        turn_threshold=float(audio_cfg.get("turn_threshold", 0.7)),
        max_silence_ms=int(audio_cfg.get("max_silence_ms", 3000)),
    )

    recorder.start()

    def set_listening(on: bool) -> bool:
        """Stop listening closes the microphone and nothing else: the
        assistants, the work under way and the conversation carry on, and
        Start listening opens it again. Turning Mr. McBeak off is the plugin's
        Stop, which ends everything."""
        if on and not recorder.listening:
            recorder.start()
            live["paused"], quiet["asleep"] = False, False
            show_note("listening again")
            live_feed.emit("microphone", on=True)
        elif not on and recorder.listening:
            recorder.stop()
            live["paused"], quiet["asleep"] = True, True   # no quiet check-ins while it cannot hear
            show_note("stopped listening; work under way carries on")
            live_feed.emit("microphone", on=False)
        return recorder.listening
    live["listen"] = set_listening

    def attend(target: str) -> dict:
        """A click on a member's card: as if it had been called by name, it
        listens for the follow-up window, so the next words go to it without
        its name. A click on the member already listening ends that window."""
        if target not in roster.members and not roster.is_group(target):
            raise KeyError(target)
        if state_mgr.current_mode == "active" and state_mgr.active_assistant == target:
            state_mgr.reset_to_passive()
            show_note("stopped listening for a question")
            return {"target": target, "listening": False}
        if not recorder.listening:
            set_listening(True)
        state_mgr.activate_assistant(target)
        name = "Team" if target == "team" else display_names.get(target, target)
        if system_cfg.get("sound_cues", True) and not tts.is_playing:
            tts.play_sound_cue("chime")
        show_note(f"{name} is listening (clicked)")
        live_feed.emit("wake", target=target, name=name)
        return {"target": target, "listening": True}
    live["attend"] = attend
    live["recorder"], live["status"] = recorder, "ok"
    print_banner(config, roster, system_cfg.get("default_assistant", "claude"))

    from core import control, escape_key
    remote = control.ControlSocket({"interrupt": lambda: "stopped" if interrupt_all("mcbeak --interrupt") else "idle"})
    try:
        remote.start()
    except OSError as err:
        logger.warning(f"`mcbeak --interrupt` will not reach this copy ({err})")
    restore_terminal = escape_key.watch(lambda: interrupt_all("the Escape key"))

    # Handle Ctrl+C cleanly
    def sig_handler(sig, frame):
        print(f"\nShutting down {app_name(config)}...")
        restore_terminal()
        remote.stop()
        conversation.close()
        recorder.stop()
        tts.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, sig_handler)
    signal.signal(signal.SIGTERM, sig_handler)
    # Ctrl+Z would only pause it, still holding the microphone and stalling the
    # audio graph for other programs, so it quits instead
    signal.signal(signal.SIGTSTP, sig_handler)

    def team_stamp():
        try:
            return team.team_path().stat().st_mtime_ns
        except OSError:
            return None

    def reload_team():
        """The team file changed: bring the listener in line without a restart."""
        try:
            fresh = team.apply(load_config(config_path))
            validate_config(fresh)
        except (team.TeamError, ValueError, yaml.YAMLError, OSError) as err:
            logger.warning(f"Team file not loaded, the team stays as it was: {err}")
            return
        before = dict(display_names)
        groups_before = {k: list(v) for k, v in roster.groups.items()}
        added, removed = roster.load(fresh)
        state_mgr.default_assistant = (fresh.get("system") or {}).get("default_assistant", state_mgr.default_assistant)
        if state_mgr.active_assistant in removed or (
                str(state_mgr.active_assistant).startswith("group:") and state_mgr.active_assistant not in roster.groups):
            state_mgr.reset_to_passive()
        for key in removed:
            held.drop(key)
        for engine in (stt, name_stt):
            if engine is not None:
                engine.hint_words, engine.lead_in = hint_words(fresh) or None, whisper_lead_in(fresh) or None
        load_voices(dispatcher.adapters[k] for k in added)
        revoiced = [k for k in dispatcher.revoiced if k in dispatcher.adapters]
        load_voices(dispatcher.adapters[k] for k in revoiced)
        for key in revoiced:
            adapter = dispatcher.adapters[key]
            logger.info(f"{key} now speaks as {adapter.voice_file} #{adapter.voice_speaker}")
            show_note(f"{display_names[key]} now speaks as {adapter.voice_file}")
            if not state_mgr.busy and not tts.is_playing:
                # Heard at once, in the new voice, without touching its conversation
                conversation.submit(TurnContext(), lambda ctx, a=adapter: conversation.speak(
                    "This is my voice now.", a.voice_file, a.voice_speaker, ctx))
        joined = [k for k in added if k not in before]
        left = [before[k] for k in removed]
        if not joined and not left:
            if groups_before != roster.groups:
                print_banner(fresh, roster, state_mgr.default_assistant)
            elif added:
                show_note("team settings updated: " + ", ".join(display_names[k] for k in added))
            return
        logger.info(f"Team reloaded: joined {joined}, left {left}")
        print_banner(fresh, roster, state_mgr.default_assistant)
        if state_mgr.busy or tts.is_playing:
            return
        for key in joined[:1]:
            adapter = dispatcher.adapters[key]
            text = f"{display_names[key]} joined the team."
            if key in roster.benched:
                text = f"{display_names[key]} is on the team but cannot answer yet: {roster.benched[key]}."
            show_reply(app_name(config), text)
            conversation.submit(TurnContext(), lambda ctx: conversation.speak(
                text, adapter.voice_file, adapter.voice_speaker, ctx))
        if left and not joined:
            say(f"{spoken_list(left)} left the team.")

    # After this many seconds with nobody speaking and nothing at work, the last
    # assistant spoken to is asked once whether it has something worth saying (a
    # question still waiting on the user, a result, a next step); it says it, or
    # stays silent. Once per quiet stretch: only the user speaking starts another.
    chime_after = max(0.0, float(system_cfg.get("chime_in_after_seconds", 0) or 0))

    def check_in_if_quiet():
        now = time.monotonic()
        busy = conversation.busy_with() is not None or conversation.queued() or tts.is_playing
        if recorder is not None and recorder.hearing:
            quiet.update(at=now, checked=False)
            return
        if busy:
            quiet["at"] = now
            return
        if quiet["checked"] or quiet["asleep"] or now - quiet["at"] < chime_after or not conversation.last_sent:
            return
        target = conversation.last_sent[0]
        adapter = dispatcher.adapters.get(target)
        if adapter is None or roster.is_group(target) or target in roster.benched:
            return
        quiet["checked"] = True
        minutes = round(chime_after / 60, 1)
        ask = (f"(Automatic check-in from {app_name(config)}, not the user: nobody has spoken for about "
               f"{minutes:g} minutes and nothing is running. If there is something the user would want to "
               "hear now, such as a question still waiting on them, a result that came in, or the next step, "
               "say it in one or two short sentences. Otherwise reply with exactly: (nothing))")
        logger.info(f"Quiet for {chime_after:.0f}s; checking in with {target}")

        def check_in(ctx):
            response, voice_file, speaker_id = dispatcher.dispatch(target, ask, context=ctx, on_step=steps_for(target, ctx))
            said = (response or "").strip()
            if ctx.cancelled.is_set() or not said or said.strip(".").lower().lstrip("(").startswith("nothing"):
                logger.info(f"{target} had nothing to add after the quiet stretch")
                return
            if conversation.record_turn(target, "(checked in after a quiet stretch)", said, ctx):
                speak_reply(target, said, voice_file, speaker_id, context=ctx)
        conversation.submit(TurnContext(), check_in, target=target)

    stamp = team_stamp()
    while True:
        time.sleep(0.5)
        if chime_after and not use_tmux:
            try:
                check_in_if_quiet()
            except Exception:
                logger.exception("Quiet check-in failed")
        now_stamp = team_stamp()
        if now_stamp != stamp and not use_tmux:
            stamp = now_stamp
            try:
                reload_team()
            except Exception:
                logger.exception("Reloading the team failed; the team stays as it was")


def claim_listener(config: dict, replace: bool) -> InstanceLock:
    """Make this the only listening copy, or explain why it cannot be and exit."""
    lock = InstanceLock()
    got = lock.acquire()
    others = other_copies(lock)
    if got and not others:
        return lock
    name = app_name(config)
    if not replace:
        lock.release()
        print(f"\n{name} is already running:", file=sys.stderr)
        for pid in others:
            print(f"  {describe(pid)}", file=sys.stderr)
        print("Only one copy can listen at a time, or both would answer every question.\n"
              "  mcbeak --replace   stop it and start this one\n"
              "  mcbeak --stop      just stop it\n", file=sys.stderr)
        sys.exit(1)
    for pid in others:
        print(f"Stopping the copy already running ({describe(pid)})...")
    left = stop_copies(others)
    if left:
        sys.exit(f"Could not stop PID {', '.join(map(str, left))}.")
    deadline = time.monotonic() + 3.0
    while not got and time.monotonic() < deadline:
        time.sleep(0.1)
        got = lock.acquire()
    if not got:
        sys.exit("Another copy started in the meantime; try again.")
    return lock


def stop_listener(config: dict) -> int:
    others = other_copies()
    if not others:
        print(f"{app_name(config)} is not running.")
        return 0
    for pid in others:
        print(f"Stopping {describe(pid)}...")
    left = stop_copies(others)
    if left:
        print(f"Could not stop PID {', '.join(map(str, left))}.", file=sys.stderr)
        return 1
    print("Stopped.")
    return 0


def mic_check(config: dict) -> int:
    """Measure the room: how quiet it is, how much of a reply comes back into
    the microphone, and how loud the user's voice arrives. Nothing is sent
    anywhere and no assistant is asked anything."""
    import numpy as np
    from core import audio_device, speech_gate
    sd = audio_device.module()
    if other_copies():
        print(f"{app_name(config)} is listening; stop it first (mcbeak --stop), or it will hear the test.", file=sys.stderr)
        return 1
    audio_cfg, tts_cfg = config.get("audio") or {}, config.get("tts") or {}
    base = float(audio_cfg.get("silence_threshold", 0.015))
    margin = float(audio_cfg.get("echo_margin", 2.0))
    tts = TTSEngine(models_dir=tts_cfg.get("models_dir", "models/piper"),
                    playback_speed=float(tts_cfg.get("playback_speed", 1.0)),
                    extra_model_dirs=tts_cfg.get("extra_model_dirs") or [])
    member = next(iter((config.get("assistants") or {}).values()))
    tts.get_or_load_voice(member.get("voice", "en_US-libritts-high.onnx"))
    gate = speech_gate.load("silero")
    guard = speech_gate.EchoGuard(base, margin, tts.recent_output_level)
    phase, rows = ["wait"], []

    def heard(indata, frames, time_info, status):
        chunk = indata[:, 0].copy()
        rms = float(np.sqrt(np.mean(chunk ** 2)))
        voiced = bool(gate(chunk, rms, False))
        needed = guard.level() if phase[0] == "reply" else base
        if phase[0] == "reply":
            guard.heard_playback(rms)
        rows.append((phase[0], rms, voiced, needed))

    def db(a, b):
        return 20 * np.log10(max(a, 1e-6) / max(b, 1e-6))

    def run_of(flags, n=3):
        streak = best = 0
        for f in flags:
            streak = streak + 1 if f else 0
            best = max(best, streak)
        return best >= n

    with sd.InputStream(samplerate=16000, channels=1, dtype="float32", blocksize=800, callback=heard):
        time.sleep(0.5)
        print("\n1/3  Stay quiet for three seconds ...", flush=True)
        phase[0] = "room"
        time.sleep(3.0)
        print("2/3  A reply is playing; stay quiet ...", flush=True)
        phase[0] = "reply"
        tts.speak("This is how a reply sounds at the microphone. The speakers reach it too, "
                  "so I am measuring how much of my own voice comes back.",
                  voice_file=member.get("voice", "en_US-libritts-high.onnx"), speaker_id=int(member.get("voice_speaker", 0)))
        phase[0] = "wait"
        time.sleep(0.6)
        print(f'3/3  Now say, as you normally would: "{app_name(config)}, can you hear me?"  (five seconds)', flush=True)
        phase[0] = "voice"
        time.sleep(5.0)
        phase[0] = "wait"

    room = [r for r in rows if r[0] == "room"]
    reply = [r for r in rows if r[0] == "reply"]
    voice = [r for r in rows if r[0] == "voice" and r[2]]
    if not room or not reply:
        print("No audio arrived from the microphone.", file=sys.stderr)
        return 1
    floor = float(np.median([r[1] for r in room]))
    echo = float(np.percentile([r[1] for r in reply], 95))
    print(f"\n  Room         level {floor:.4f}; {sum(r[2] for r in room)} of {len(room)} frames sounded like speech")
    if max(r[1] for r in rows) < 0.001:
        print("               The microphone is delivering almost nothing. Check that it is the right one,\n"
              "               not muted, and that its input volume is not at zero.")
    print(f"  Reply echo   level {echo:.4f} at its loudest ({db(echo, floor):+.0f} dB over the room); "
          f"{sum(r[2] for r in reply)} of {len(reply)} frames sounded like speech")
    old = run_of([r[1] > base for r in reply])
    new = run_of([r[2] and r[1] > r[3] for r in reply])
    print(f"  Fixed level  ({base}): the reply {'WOULD interrupt itself' if old else 'would not interrupt itself'}")
    print(f"  Echo guard   (margin {margin}): the reply {'WOULD interrupt itself' if new else 'would not interrupt itself'}"
          + (f"; learned echo gain {guard.gain:.3f}" if guard.gain is not None else ""))
    need = float(np.median([r[3] for r in reply if np.isfinite(r[3])] or [base]))
    if not voice:
        print("  Your voice   nothing that sounded like speech was heard in the five seconds")
        print(f"               To talk over a reply at this volume a voice must reach about {need:.4f} at the microphone.")
    else:
        level = float(np.median([r[1] for r in voice]))
        print(f"  Your voice   level {level:.4f} ({db(level, floor):+.0f} dB over the room, {db(level, echo):+.0f} dB over the echo), "
              f"{len(voice) * 0.05:.1f} s of speech")
        print(f"               To talk over a reply at this volume it must reach about {need:.4f}: "
              + ("it does." if level > need else "it does NOT. Turn the speakers down, move the microphone "
                 "closer to you, or use headphones."))
    print()
    return 0


def test_voices(config: dict):
    """Say a line in each team member's voice."""
    assistants = config.get("assistants", {})
    tts_cfg = config.get("tts", {})
    tts = TTSEngine(
        models_dir=tts_cfg.get("models_dir", "models/piper"),
        playback_speed=float(tts_cfg.get("playback_speed", 1.0)),
        extra_model_dirs=tts_cfg.get("extra_model_dirs") or [],
    )

    print("\n🔊 Testing Audio Voices for all assistants...\n")
    sample_phrases = {
        "claude": "Hello, I am Claude Code. Ready to analyze architecture and refactor code.",
        "grok": "Grok here! What are we building or debugging today?",
        "antigravity": "Antigravity online. Full agentic tooling and skills ready for deployment.",
        "cursor": "Cursor Agent active. Scanning workspace and prepared for code generation.",
        "guaardvark": "Guaardvark system operational. Standing by for instructions.",
    }

    for key, a in assistants.items():
        name = a.get("name", key)
        voice = a.get("voice", "en_US-libritts-high.onnx")
        speaker = a.get("voice_speaker", 0)
        phrase = sample_phrases.get(key, f"Hello from {name}.")

        print(f"🗣️  Speaking as [{name}] (Voice: {voice}, Speaker: {speaker})...")
        print(f"   \"{phrase}\"")
        tts.speak(phrase, voice_file=voice, speaker_id=speaker)
        time.sleep(0.5)

    print("\n✅ Voice test completed!\n")


def team_command(argv) -> int:
    """`mcbeak team`: see, add to and remove from the team. It only edits the
    team file; a copy that is listening picks the change up by itself."""
    parser = argparse.ArgumentParser(prog="mcbeak team", description="Who is on the team")
    parser.add_argument("--config", default="config.yaml", help=argparse.SUPPRESS)
    actions = parser.add_subparsers(dest="action")
    actions.add_parser("list", help="Show the team (also what plain `mcbeak team` does)")
    add = actions.add_parser("add", help="Add a member, e.g. `mcbeak team add Grok` or `mcbeak team add Ada claude`")
    add.add_argument("name", help="What you will call it out loud")
    add.add_argument("kind", nargs="?", help=f"{', '.join(team.KINDS)} (not needed when the name is the kind)")
    add.add_argument("--model", help="Model to use (required for ollama; otherwise the program's own default)")
    add.add_argument("--folder", help="Folder it works in (default: where mcbeak is started)")
    add.add_argument("--permissions", choices=["readonly", "full"], help="readonly (default) or full")
    add.add_argument("--voice", help='e.g. "kokoro:af_bella" (default: a voice nobody else has)')
    add.add_argument("--role", help="A standing brief, added to everything it is asked")
    add.add_argument("--host", help="ollama: where Ollama runs (default http://127.0.0.1:11434)")
    remove = actions.add_parser("remove", help="Take a member off the team")
    remove.add_argument("name")
    voice = actions.add_parser("voice", help="Give a member a voice, e.g. `mcbeak team voice Claude kokoro:af_heart`; "
                                             "`mcbeak team voice` lists the voices installed here")
    voice.add_argument("name", nargs="?", help="The member")
    voice.add_argument("voice", nargs="?", help='The voice, or "auto" for one nobody else on the team has')
    voice.add_argument("--speaker", type=int, help="For a Piper voice with several speakers: which one")
    voice.add_argument("--play", action="store_true", help="Say a line in the voice through the speakers")
    group = actions.add_parser("group", help='Part of the team under one name, e.g. `mcbeak team group reviewers Ada Grok` '
                                             'for "Hey reviewers ..."; no members deletes the group')
    group.add_argument("name", help="What you will call the group out loud")
    group.add_argument("members", nargs="*", help="Member names")
    args = parser.parse_args(argv)
    try:
        raw = load_config(args.config)
    except ValueError as err:
        print(err, file=sys.stderr)
        return 1
    path = team.team_path()
    try:
        if args.action == "add":
            kind = team.KIND_ALIASES.get(str(args.kind or team.slug(args.name)).lower(),
                                         str(args.kind or team.slug(args.name)).lower())
            if kind == "ollama":
                from adapters.ollama_adapter import OllamaAdapter, DEFAULT_HOST, installed_models
                host = args.host or DEFAULT_HOST
                if not args.model:
                    try:
                        have = ", ".join(installed_models(host)) or "none yet (ollama pull MODEL)"
                    except Exception:
                        have = f"unknown, Ollama is not answering at {host}"
                    raise team.TeamError(f"Say which model {args.name} is, with --model. Installed: {have}")
                reason = OllamaAdapter({"name": args.name, "model": args.model, "host": host}).unavailable()
                if reason:
                    raise team.TeamError(f"{args.name} cannot join: {reason}.")
            entry = team.add_member(raw, args.name, args.kind, path=path, model=args.model, folder=args.folder,
                                    permissions=args.permissions, voice=args.voice, role=args.role, host=args.host)
            said = bare_name((entry.get("wake_words") or [args.name])[0])
            print(f'{entry["name"]} is on the team. Say "Hey {said}, ..." (voice {entry["voice"]}, '
                  f'permissions {entry.get("permissions", "readonly")}).')
            if entry["kind"] in team.CLOUD_KINDS:
                print(f"What you say to {entry['name']} is sent by its own program to its maker; nothing else is.")
            else:
                print(f"{entry['name']} runs on your own machines; nothing you say to it leaves them.")
            print(f"Team file: {path}\nA copy that is listening picks this up by itself.")
            return 0
        if args.action == "remove":
            member = team.remove_member(raw, args.name, path=path)
            print(f"{member['name']} is off the team. Team file: {path}")
            return 0
        if args.action == "voice":
            from core import voices
            if not args.name:
                by_group = {}
                for v in voices.available(raw):
                    by_group.setdefault(v["group"], []).append(
                        v["id"] + (f" (speakers 0 to {v['speakers'] - 1})" if v["speakers"] > 1 else ""))
                for heading, names in by_group.items():
                    print(f"{heading}:\n  " + "\n  ".join(names))
                print("\nmcbeak team voice NAME VOICE gives a member one; add --play to hear it.")
                return 0
            if not args.voice:
                entries = list(team.apply(load_config(args.config), path=path)["assistants"].values())
                entry = team.find(entries, args.name)
                if entry is None:
                    raise team.TeamError(f"There is no team member called {args.name}. On the team: "
                                         f"{', '.join(e.get('name', '?') for e in entries)}.")
                print(f'{entry["name"]} speaks as {entry["voice"]}'
                      + (f' #{entry["voice_speaker"]}' if entry.get("voice_speaker") else "") + ".")
                return 0
            auto = args.voice.lower() in ("auto", "automatic", "default")
            entry = team.set_member(raw, args.name, path=path, voice=None if auto else args.voice,
                                    voice_speaker=None if auto or args.speaker is None else args.speaker)
            shown = entry["voice"] + (f' #{entry["voice_speaker"]}' if entry.get("voice_speaker") else "")
            print(f'{entry["name"]} now speaks as {shown}. A copy that is listening picks this up by itself.')
            if args.play:
                audio_or_exit(raw, microphone=False)
                tts_cfg = raw.get("tts") or {}
                TTSEngine(models_dir=tts_cfg.get("models_dir", "models/piper"),
                          playback_speed=float(tts_cfg.get("playback_speed", 1.0)),
                          extra_model_dirs=tts_cfg.get("extra_model_dirs") or []).speak(
                    f"Hello, this is {entry['name']}. This is how I sound when I answer.",
                    voice_file=entry["voice"], speaker_id=int(entry.get("voice_speaker") or 0))
            return 0
        if args.action == "group":
            made = team.set_group(raw, args.name, args.members, path=path)
            if made is None:
                print(f"The group {args.name} is gone. Team file: {path}")
            else:
                names = team.apply(load_config(args.config), path=path)["assistants"]
                print(f'Say "Hey {made["name"]}, ..." to ask '
                      f'{spoken_list(names[m].get("name", m) for m in made["members"] if m in names)}. Team file: {path}')
            return 0
        config = team.apply(raw, path=path)
    except team.TeamError as err:
        print(err, file=sys.stderr)
        return 1
    rows = [("Say", "Name", "Kind", "Model", "Folder", "Voice", "Permissions")]
    for key, a in config["assistants"].items():
        rows.append((f'"Hey {bare_name((a.get("wake_words") or [key])[0])}"', a.get("name", key), a.get("kind", ""),
                     str(a.get("model") or "default"),
                     "-" if a.get("kind") in ("ollama", "guaardvark") else str(a.get("folder") or a.get("workspace") or "where started"),
                     str(a.get("voice", "")).replace("en_US-", "").replace(".onnx", "")
                     + (f" #{a['voice_speaker']}" if a.get("voice_speaker") else ""),
                     "talks only" if a.get("kind") == "ollama" else a.get("permissions", "readonly")))
    widths = [max(len(r[i]) for r in rows) + 2 for i in range(len(rows[0]))]
    print()
    for row in rows:
        print("  " + "".join(f"{cell:<{w}}" for cell, w in zip(row, widths)).rstrip())
    for note in config.get("team_notes") or []:
        print(f"  {note}")
    for key, grp in (config.get("groups") or {}).items():
        print(f'  "Hey {grp["name"]}" asks ' + spoken_list(config["assistants"][m].get("name", m) for m in grp["members"]))
    if config.get("team_file"):
        print(f"\n  Team file: {config['team_file']}")
    else:
        print(f"\n  This is the starting team: every assistant in config.yaml that is installed here.\n"
              f"  Your first `mcbeak team add` or `remove` writes it to {path}; after that the file is the team.")
    print("  mcbeak team add NAME [KIND] [--model M] [--folder DIR] [--permissions full] [--role TEXT]\n"
          "  mcbeak team remove NAME\n"
          "  mcbeak team group GROUP NAME NAME ...     (\"Hey GROUP ...\" asks just them)\n")
    return 0


def audio_or_exit(config: dict, microphone: bool = True):
    """Stop with one plain sentence when the speakers (and the microphone, when
    it is needed) cannot be used, before any model loads."""
    from core import audio_device
    audio_cfg = config.get("audio") or {}
    problem = audio_device.output_problem()
    if microphone and not problem:
        problem = audio_device.input_problem(int(audio_cfg.get("sample_rate", 16000)), int(audio_cfg.get("channels", 1)))
    if problem:
        sys.exit(problem + "\nCommands that need no audio still work: mcbeak team, mcbeak settings, "
                 "mcbeak transcript, mcbeak --cli NAME \"question\", mcbeak --doctor.")


# The settings `mcbeak settings` shows in effect: what decides whether the
# listener runs well on this machine
SHOWN_SETTINGS = ("stt.model_size", "stt.name_check_model", "stt.device", "stt.compute_type",
                  "audio.vad", "audio.turn_detection", "emotion.enabled", "tts.models_dir",
                  "system.remember_conversations")


def _leaves(data: dict, prefix: str = ""):
    for key, value in data.items():
        if isinstance(value, dict) and value:
            yield from _leaves(value, f"{prefix}{key}.")
        else:
            yield f"{prefix}{key}", value


def settings_command(argv) -> int:
    """`mcbeak settings`: where your settings file is, what it sets, and the
    settings in effect that matter most on a new machine."""
    parser = argparse.ArgumentParser(prog="mcbeak settings",
                                     description="Show your settings file and the settings in effect")
    parser.add_argument("--config", default="config.yaml", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    path = local_settings.settings_path()
    try:
        mine = local_settings.parse(local_settings.read_text(path), str(path))
        config = load_config(args.config)
        validate_config(config)
    except (ValueError, OSError) as err:
        print(err, file=sys.stderr)
        return 1
    print(f"\n  Settings file: {path}" + ("" if path.exists() else " (not created yet; config.yaml applies as shipped)"))
    if mine:
        print("  It sets:")
        for key, value in _leaves(mine):
            print(f"    {key}: {value}")
    print(f"  Defaults: {PROJECT_ROOT / args.config}\n  In effect:")
    for key in SHOWN_SETTINGS:
        value = config
        for part in key.split("."):
            value = value.get(part) if isinstance(value, dict) else None
        print(f"    {key}: {'' if value is None else value}")
    print(f"  Team file: {team.team_path()}" + ("" if team.team_path().exists() else " (not created yet)"))
    print("  Change a setting by adding it to the settings file, e.g.\n"
          "    stt:\n      device: cpu\n  `mcbeak --doctor` checks the result.\n")
    return 0


def main():
    # A native crash (PortAudio, CTranslate2, onnxruntime) prints every thread's Python stack
    faulthandler.enable()
    parser = argparse.ArgumentParser(description="Voice cockpit for AI coding assistants",
                                     epilog="`mcbeak team` shows the team; `mcbeak team add NAME [KIND]` and "
                                            "`mcbeak team remove NAME` change it. `mcbeak project \"...\"` gives "
                                            "the team a job to work on together. `mcbeak settings` shows your "
                                            "settings file and the settings in effect. `mcbeak transcript` writes "
                                            "out a session as a who-said-what script.")
    parser.add_argument("--doctor", action="store_true", help="Check configuration and local dependencies without submitting prompts")
    parser.add_argument("--listen", action="store_true", help="Listen continuously (also what plain `mcbeak` does)")
    parser.add_argument("--tmux", action="store_true", help="Launch 5-pane Tmux Cockpit and voice daemon")
    parser.add_argument("--replace", action="store_true", help="Stop the copy already listening, then start listening")
    parser.add_argument("--stop", action="store_true", help="Stop the copy that is listening")
    parser.add_argument("--interrupt", action="store_true",
                        help="Stop whoever is working in the copy that is listening (what Esc does in its terminal)")
    parser.add_argument("--test-voice", action="store_true", help="Preview voices for all assistants")
    parser.add_argument("--mic-check", action="store_true",
                        help="Measure room noise, the echo of a reply at the microphone, and your voice")
    parser.add_argument("--cli", nargs=2, metavar=("TARGET", "PROMPT"), help="Direct text execution (e.g. --cli claude 'what is 2+2')")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--verbose", action="store_true", help="Also show the technical log lines in the terminal")
    parser.add_argument("--status-port", type=int, metavar="N",
                        help="While listening, answer GET /health on 127.0.0.1:N (also $MCBEAK_STATUS_PORT; off by default)")

    if len(sys.argv) > 1 and sys.argv[1] in ("team", "settings", "transcript"):
        # Output piped into head or less ends quietly when the reader stops (a
        # library loaded above leaves SIGPIPE blocked, so it is unblocked too)
        signal.signal(signal.SIGPIPE, signal.SIG_DFL)
        signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGPIPE})
    if len(sys.argv) > 1 and sys.argv[1] == "team":
        sys.exit(team_command(sys.argv[2:]))
    if len(sys.argv) > 1 and sys.argv[1] == "settings":
        sys.exit(settings_command(sys.argv[2:]))
    if len(sys.argv) > 1 and sys.argv[1] == "project":
        job_parser = argparse.ArgumentParser(
            prog="mcbeak project",
            description="Give the team a job to work on together, in text: one member leads, hands out the "
                        "parts, and delivers one result. By voice: \"Hey team, work together to ...\"")
        job_parser.add_argument("job", help="What the team should make or work out")
        job_parser.add_argument("--lead", default="", metavar="NAME", help="Who leads (default: the default assistant)")
        job_parser.add_argument("--group", default="", metavar="GROUP", help="Only the members of this group")
        job_parser.add_argument("--rounds", type=int, metavar="N",
                                help="Rounds of work, counting the first (default: council.together.rounds)")
        job_parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
        job_args = job_parser.parse_args(sys.argv[2:])
        try:
            job_config = team.apply(load_config(job_args.config))
        except team.TeamError as err:
            sys.exit(str(err))
        console_detail(False)
        sys.exit(run_job_text(job_config, job_args.job, job_args.lead, job_args.rounds, job_args.group))
    if len(sys.argv) > 1 and sys.argv[1] == "transcript":
        from core import transcript
        sys.exit(transcript.main(sys.argv[2:], log_path()))
    args = parser.parse_args()
    try:
        config = team.apply(load_config(args.config))
    except (ValueError, OSError) as err:   # TeamError, a broken settings file, a missing config
        sys.exit(str(err))
    console_detail(args.verbose or str((config.get("system") or {}).get("console", "")).lower() == "verbose")

    if args.doctor:
        from core.diagnostics import doctor
        sys.exit(doctor(config))
    if args.stop:
        sys.exit(stop_listener(config))
    if args.interrupt:
        from core import control
        answer = control.send("interrupt")
        if answer is None:
            running = bool(other_copies())
            sys.exit(f"{app_name(config)} is listening but was started before it could be interrupted this way; "
                     "restart it with mcbeak --replace." if running else f"{app_name(config)} is not running.")
        print("Stopped." if answer == "stopped" else "Nobody was working.")
        sys.exit(0)
    if args.mic_check:
        audio_or_exit(config)
        sys.exit(mic_check(config))
    if args.test_voice:
        audio_or_exit(config, microphone=False)
        test_voices(config)
    elif args.cli:
        target, prompt = args.cli
        assistants_cfg = config.get("assistants", {})
        dispatcher = AdapterDispatcher(assistants_cfg)
        names = {k: a.get("name", k.title()) for k, a in assistants_cfg.items()}
        group_key = f"group:{team.slug(target)}"
        is_group = target.lower() == "team" or group_key in (config.get("groups") or {})
        asked = teamwork.request(prompt, job_names(assistants_cfg, list(assistants_cfg))) \
            if is_group and job_settings(config)["enabled"] else None
        if asked:
            sys.exit(run_job_text(config, asked[0], asked[1] or "", group="" if target.lower() == "team" else target))
        if is_group:
            council_cfg = config.get("council", {}) or {}
            members = [m for m in (council_cfg.get("members") or list(assistants_cfg)) if m in dispatcher.adapters]
            if target.lower() != "team":
                members = [m for m in config["groups"][group_key]["members"] if m in dispatcher.adapters]
            members = [m for m in members if not dispatcher.adapters[m].unavailable()]
            for note in config.get("team_notes") or []:
                show_note(note)
            if not members:
                sys.exit("Nobody on the team can answer here. `mcbeak team` shows who is on it and what is missing.")
            heard = StateManager()
            run_council(prompt, members, names, dispatcher.dispatch,
                        lambda m: heard.recent_transcript(exclude_assistant=m, names=names),
                        parallel=bool(council_cfg.get("parallel", True)),
                        reply_order=council_cfg.get("reply_order", "completion"),
                        roles={m: dispatcher.adapters[m].role for m in members},
                        on_answer=lambda member, result: heard.record_turn(member, prompt, result[0]),
                        on_reply=lambda member, reply, _voice, _speaker: show_reply(names.get(member, member), reply))
        else:
            key = target.lower()
            if key not in dispatcher.adapters:
                found = team.find([{"name": a.get("name", k), "kind": k} for k, a in assistants_cfg.items()], target)
                key = found["kind"] if found else key
            adapter = dispatcher.adapters.get(key)
            if adapter is None:
                # A member left out because its program is missing says so, and how to add it
                absent = next((n for n in config.get("team_notes") or []
                               if team.slug(n).startswith(team.slug(target) + "_")
                               or team.slug(n).startswith(team.slug(names.get(key, target)) + "_")), None)
                sys.exit(absent or f"There is no team member called {target}. On the team: {', '.join(names.values())}.")
            reason = adapter.unavailable()
            if reason:
                sys.exit(f"{names.get(key, key)} cannot answer here: {reason}.")
            resp, voice, speaker = dispatcher.dispatch(key, build_prompt(
                prompt, key, names.get(key, key), "", [],
                hint=not getattr(adapter, "spoken_system", False), role=adapter.role))
            show_reply(names.get(key, key), resp)
    else:
        # Plain `mcbeak` listens. Checked before any model loads or the
        # microphone opens; the lock is held until exit.
        try:
            status_port = port_from(args.status_port)
        except ValueError as err:
            sys.exit(str(err))
        audio_or_exit(config)
        lock = claim_listener(config, replace=args.replace)  # noqa: F841 (kept open)
        run_voice_daemon(config, use_tmux=args.tmux, config_path=args.config, status_port=status_port)


if __name__ == "__main__":
    main()
