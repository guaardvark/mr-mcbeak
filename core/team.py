"""
The team: who is in the room.

A member is a name plus a kind (claude, codex, grok, antigravity, cursor,
guaardvark, ollama). The team is kept in one small file the user owns,

    ~/.config/mcbeak/team.yaml        (or $MCBEAK_TEAM)

    team:
      - name: Claude
        kind: claude
      - name: Ada
        kind: claude
        folder: ~/projects/site
        model: claude-haiku-5-5
        role: You review changes before they land.
      - name: Gemma
        kind: ollama
        model: gemma4:12b

    groups:                      # optional: "Hey reviewers ..." asks just these
      reviewers: [Ada, Claude]

and everything else is filled in: wake words from the name, a voice nobody
else on the team has, and the kind's settings from config.yaml. Without the
file, the team is every assistant in config.yaml whose program is installed.

The file is the whole interface: `mcbeak team add/remove` edit it, a running
copy reloads it when it changes, and any other program (a Guaardvark page,
another machine syncing the file) can manage the team the same way.
"""
import os
import re
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml

from core.wake_word_matcher import levenshtein_distance

KINDS = ("claude", "codex", "grok", "antigravity", "cursor", "guaardvark", "ollama")
KIND_ALIASES = {"agy": "antigravity", "gemini": "antigravity", "local": "ollama"}
# What a kind needs installed, said when it is missing
KIND_PROGRAM = {"claude": "claude", "codex": "codex", "grok": "grok", "antigravity": "agy", "cursor": "agent"}
# Where each kind's program is installed from, named when it is missing
KIND_DOCS = {"claude": "Claude Code, https://code.claude.com/docs/en/quickstart",
             "codex": "Codex CLI, https://github.com/openai/codex",
             "grok": "Grok Build, https://docs.x.ai/build/overview",
             "antigravity": "Antigravity CLI, https://antigravity.google/docs/cli/overview",
             "cursor": "Cursor CLI, https://cursor.com/docs/cli/installation"}
# Kinds that send what you say to them to a company's servers
CLOUD_KINDS = ("claude", "codex", "grok", "antigravity", "cursor")
# Settings a member takes from its kind's entry in config.yaml
KIND_KEYS = ("cli_cmd", "mode", "mcp", "api_url", "use_rag", "effort", "confirm_first", "timeout_seconds",
             "keep_alive")
# Settings that belong to the member the config.yaml entry is named after
IDENTITY_KEYS = ("wake_words", "phonetic_variants", "voice", "voice_speaker", "description")
# What a member in the team file may set
MEMBER_KEYS = ("name", "kind", "folder", "workspace", "model", "permissions", "role", "voice", "voice_speaker",
               "wake_words", "phonetic_variants", "host", "mcp", "effort", "timeout_seconds", "think",
               "api_url", "use_rag", "history_messages", "confirm_first", "cli_cmd", "keep_alive")
# Member settings that are text when set
_TEXT_KEYS = ("kind", "folder", "workspace", "model", "permissions", "role", "voice", "host", "api_url", "cli_cmd")
# Settings that change how a member sounds and nothing about how it works
VOICE_KEYS = ("voice", "voice_speaker")

# Voices handed out to members that do not name one. The first ten were heard
# clearly by Whisper when measured (64-65 of 67 words); the rest are unmeasured.
KOKORO_VOICES = ("am_michael", "bm_george", "am_adam", "bm_lewis", "am_echo", "bm_daniel", "am_eric",
                 "bm_fable", "am_liam", "am_onyx", "af_heart", "bf_emma", "af_bella", "bf_alice",
                 "af_nicole", "af_sarah", "bf_lily", "af_nova")
PIPER_FALLBACK = ("en_US-libritts-high.onnx", (430, 3, 24, 42, 12, 60, 101, 150, 200, 250))

# Words a member cannot be called: they already mean something when spoken
RESERVED = {"team", "everyone", "everybody", "stop", "sleep", "repeat", "yes", "no", "yeah", "nope", "okay",
            "ok", "hey", "hi", "hello", "yo", "cancel", "wait", "sure", "fine", "new", "add", "remove"}


class TeamError(ValueError):
    """Something about the team the user has to fix; the message says what."""


def team_path() -> Path:
    if os.environ.get("MCBEAK_TEAM"):
        return Path(os.path.expanduser(os.environ["MCBEAK_TEAM"]))
    base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return base / "mcbeak" / "team.yaml"


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")


def spoken(name: str) -> str:
    """A name as the wake-word matcher sees it: lower case, letters and digits."""
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", str(name).lower()).split())


def kind_of(key: str, entry: dict) -> str:
    kind = str(entry.get("kind") or entry.get("target_id") or key).lower()
    return KIND_ALIASES.get(kind, kind)


def templates(config: dict) -> Dict[str, Tuple[str, dict]]:
    """kind -> (key, entry) of the config.yaml assistant that describes it."""
    found: Dict[str, Tuple[str, dict]] = {}
    for key, entry in (config.get("assistants") or {}).items():
        found.setdefault(kind_of(key, entry), (key, entry))
    return found


def _read_file(path: Optional[Path] = None) -> Optional[dict]:
    path = path or team_path()
    if not path.exists():
        return None
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as err:
        raise TeamError(f"{path} is not valid YAML: {err}")
    if isinstance(data, list):
        data = {"team": data}
    members = data.get("team") if isinstance(data, dict) else None
    if not isinstance(members, list) or not all(isinstance(m, dict) for m in members):
        raise TeamError(f"{path} must hold a list of members under 'team:'")
    groups = data.get("groups") or {}
    if not isinstance(groups, dict) or not all(isinstance(v, list) for v in groups.values()):
        raise TeamError(f"{path}: 'groups:' must map each group name to a list of member names")
    return {"team": members, "groups": {str(k): [str(n) for n in v] for k, v in groups.items()}}


def read_team(path: Optional[Path] = None) -> Optional[List[dict]]:
    """The members in the team file, or None when there is no file."""
    data = _read_file(path)
    return None if data is None else data["team"]


def read_groups(path: Optional[Path] = None) -> Dict[str, List[str]]:
    """Group name -> member names, as written in the team file."""
    data = _read_file(path)
    return {} if data is None else data["groups"]


def write_team(members: List[dict], path: Optional[Path] = None, groups: Optional[Dict[str, List[str]]] = None):
    """Write the team file. groups=None keeps the groups already in it."""
    path = path or team_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    if groups is None:
        groups = read_groups(path)
    head = ("# Who is on the team. Edit here or with `mcbeak team add/remove/group`;\n"
            "# a running copy picks the change up by itself.\n"
            f"# Kinds: {', '.join(KINDS)}\n")
    data = {"team": members}
    if groups:
        data["groups"] = groups
    body = yaml.safe_dump(data, sort_keys=False, allow_unicode=True, default_flow_style=False)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(head + body, encoding="utf-8")
    os.replace(tmp, path)


def _own_name(member_name: str, key: str, entry: dict) -> bool:
    """Whether a member is the one a config.yaml entry is named after
    ("Claude", "claude" and "Claude Code" are all that entry's own member)."""
    names = {slug(key), slug(entry.get("name", "")), slug(kind_of(key, entry))}
    names |= {slug(w) for w in (entry.get("wake_words") or [])[:1]}
    return slug(member_name) in names - {""}


def default_wake_words(name: str) -> List[str]:
    said = spoken(name)
    return [said, f"hey {said}", f"ok {said}", f"okay {said}", f"hello {said}"]


def _sounds_like(a: str, b: str) -> bool:
    a, b = a.replace(" ", ""), b.replace(" ", "")
    if not a or not b:
        return False
    distance = levenshtein_distance(a, b)
    if max(len(a), len(b)) <= 4:
        return distance <= 1
    return 1.0 - distance / max(len(a), len(b)) >= 0.7


def check_name(name: str, taken: Dict[str, List[str]], config: dict):
    """Refuse a name that could not be told apart by ear. `taken` maps each
    current member's name to the phrases it answers to."""
    said = spoken(name)
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9 .'-]{1,23}", name.strip()) or not said:
        raise TeamError(f'"{name}" cannot be a name: use 2 to 24 letters, digits or spaces, starting with a letter.')
    if set(said.split()) & RESERVED:
        raise TeamError(f'"{name}" cannot be a name: it contains a word that is already a spoken command.')
    system_words = {spoken(bare) for bare in [(config.get("system") or {}).get("name", "")]
                    + list(config.get("coordinator_wake_words") or [])
                    + list((config.get("council") or {}).get("wake_words") or [])}
    for word in system_words - {""}:
        if _sounds_like(said, re.sub(r"^(hey|ok|okay|hi|hello|yo) ", "", word)):
            raise TeamError(f'"{name}" sounds too much like "{word}", which the app itself answers to.')
    for other, phrases in taken.items():
        for phrase in phrases:
            bare = re.sub(r"^(hey|ok|okay|hi|hello|yo) ", "", spoken(phrase))
            if _sounds_like(said, bare):
                raise TeamError(f'"{name}" sounds too much like "{bare}", which {other} answers to. '
                                "Pick a name that is easy to tell apart by ear.")


def _voice_pool(root: Path) -> List[Tuple[str, int]]:
    kokoro = root / "models" / "kokoro"
    if (kokoro / "kokoro-v1.0.onnx").exists() and (kokoro / "voices-v1.0.bin").exists():
        return [(f"kokoro:{v}", 0) for v in KOKORO_VOICES]
    return [(PIPER_FALLBACK[0], n) for n in PIPER_FALLBACK[1]]


def resolve(members: List[dict], config: dict, root: Optional[Path] = None) -> Dict[str, dict]:
    """Team-file members as full assistant entries, keyed by member."""
    root = root or Path(__file__).resolve().parent.parent
    kinds = templates(config)
    out: Dict[str, dict] = {}
    taken: Dict[str, List[str]] = {}
    for raw in members:
        name = str(raw.get("name") or "").strip()
        if not name:
            raise TeamError("A team member has no name.")
        kind = KIND_ALIASES.get(str(raw.get("kind") or slug(name)).lower(), str(raw.get("kind") or slug(name)).lower())
        if kind not in KINDS:
            raise TeamError(f'{name}: unknown kind "{raw.get("kind")}". Kinds: {", ".join(KINDS)}.')
        unknown = [k for k in raw if k not in MEMBER_KEYS]
        if unknown:
            raise TeamError(f"{name}: unknown setting {', '.join(unknown)}.")
        tkey, tentry = kinds.get(kind, (kind, {}))
        own = bool(tentry) and _own_name(name, tkey, tentry) and tkey not in out
        key = tkey if own else slug(name)
        if key in out or key in ("team", "coordinator"):
            raise TeamError(f'Two team members are called "{name}".')
        entry = {k: tentry[k] for k in KIND_KEYS if k in tentry}
        if own:
            entry.update({k: tentry[k] for k in IDENTITY_KEYS if k in tentry})
            entry["name"] = tentry.get("name", name)
        else:
            entry["name"] = name
            check_name(name, taken, config)
        # Guaardvark has no read-only mode to enforce, so read-only would mean
        # it refuses every request; it runs on the user's own machine
        entry["permissions"] = "full" if kind == "guaardvark" else "readonly"
        entry.update({k: v for k, v in raw.items() if k not in ("name", "kind") and v is not None})
        entry["kind"] = kind
        entry.setdefault("wake_words", default_wake_words(name))
        taken[entry["name"]] = list(entry["wake_words"]) + list(entry.get("phonetic_variants") or [])
        out[key] = entry
    # Voices last, so a member that names one keeps it and the rest avoid it
    used = {(e["voice"], int(e.get("voice_speaker", 0))) for e in out.values() if e.get("voice")}
    pool = [v for v in _voice_pool(root) if v not in used]
    for entry in out.values():
        if not entry.get("voice"):
            voice, speaker = pool.pop(0) if pool else _voice_pool(root)[0]
            entry["voice"], entry["voice_speaker"] = voice, speaker
        entry.setdefault("voice_speaker", 0)
    return out


def resolve_groups(groups: Dict[str, List[str]], team: Dict[str, dict], config: dict) -> Dict[str, dict]:
    """Groups from the team file as {"group:<slug>": {"name", "members", "wake_words"}},
    members given as team keys."""
    listing = [{"name": e.get("name", k), "kind": e.get("kind", ""), "key": k} for k, e in team.items()]
    taken = {e.get("name", k): list(e.get("wake_words") or []) + list(e.get("phonetic_variants") or [])
             for k, e in team.items()}
    out: Dict[str, dict] = {}
    for name, wanted in groups.items():
        check_name(name, taken, config)
        keys = []
        for who in wanted:
            member = find(listing, who)
            if member is None:
                raise TeamError(f'Group "{name}" names {who}, who is not on the team.')
            if member["key"] not in keys:
                keys.append(member["key"])
        if not keys:
            raise TeamError(f'Group "{name}" has nobody in it.')
        shown = " ".join(w.capitalize() for w in spoken(name).split())
        taken[shown] = default_wake_words(name)
        out[f"group:{slug(name)}"] = {"name": shown, "members": keys, "wake_words": default_wake_words(name)}
    return out


def check_voices(members: List[dict], config: dict, root: Optional[Path] = None):
    """Refuse a voice a member names that is not installed on this machine."""
    from core import voices
    for member in members:
        if member.get("voice") is None and member.get("voice_speaker") is None:
            continue
        if member.get("voice") is None:
            raise TeamError(f"{member.get('name')}: voice_speaker needs a voice to go with it.")
        reason = voices.problem(member["voice"], member.get("voice_speaker"), config, root)
        if reason:
            raise TeamError(f"{member.get('name')}: {reason}.")


def install_hint(kind) -> str:
    """ " (install: Grok Build, https://...)" for a kind with a program, else ""."""
    docs = KIND_DOCS.get(str(kind or ""))
    return f" (install: {docs})" if docs else ""


def missing_program(entry: dict) -> Optional[str]:
    """The program a member needs that is not installed here, or None."""
    program = KIND_PROGRAM.get(entry.get("kind") or "")
    if not program:
        return None
    names = [entry.get("cli_cmd") or program] + (["cursor-agent"] if program == "agent" else [])
    return None if any(shutil.which(n) for n in names) else names[0]


def apply(config: dict, path: Optional[Path] = None, root: Optional[Path] = None) -> dict:
    """Put the team into `config`: `assistants` becomes the members that can
    run here, the council and the default assistant follow, and
    config["team_notes"] lists who was left out and why."""
    members = read_team(path)
    notes = []
    if members is None:
        team = {}
        for key, entry in (config.get("assistants") or {}).items():
            team[key] = dict(entry, kind=kind_of(key, entry))
    else:
        team = resolve(members, config, root)
    present = {}
    for key, entry in team.items():
        program = missing_program(entry)
        if program:
            notes.append(f"{entry.get('name', key)} is not on the team here: the {program} command is not installed"
                         f"{install_hint(entry.get('kind'))}.")
        else:
            present[key] = entry
    if not present:
        raise TeamError("Nobody on the team can run on this machine. " + " ".join(notes)
                        + " Add someone with: mcbeak team add NAME KIND")
    groups = resolve_groups(read_groups(path), team, config) if members is not None else {}
    for group in groups.values():
        group["members"] = [m for m in group["members"] if m in present]
    config["groups"] = {key: group for key, group in groups.items() if group["members"]}
    config["assistants"] = present
    config["team_notes"] = notes
    # Names of the assistants config.yaml describes, given to speech recognition
    # so one that is not on the team yet can still be asked to join by voice
    config["known_names"] = [" ".join(w.capitalize() for w in spoken((e.get("wake_words") or [k])[0]).split())
                             for k, e in (config.get("assistants") or {}).items()]
    config["team_file"] = str(path or team_path()) if members is not None else ""
    council = dict(config.get("council") or {})
    listed = council.get("members") if members is None else None
    council["members"] = [m for m in (listed or list(present)) if m in present] or list(present)
    config["council"] = council
    system = dict(config.get("system") or {})
    aliases = set(present) | {e.get("target_id") for e in present.values()}
    if system.get("default_assistant", "claude") not in aliases:
        system["default_assistant"] = next(iter(present))
    config["system"] = system
    return config


def current_members(config: dict, path: Optional[Path] = None) -> List[dict]:
    """The team as a list for the team file: the file's own members, or, before
    the file exists, the installed assistants from config.yaml."""
    members = read_team(path)
    if members is not None:
        return members
    out = []
    for key, entry in (config.get("assistants") or {}).items():
        kind = kind_of(key, entry)
        if missing_program(dict(entry, kind=kind)):
            continue
        member = {"name": entry.get("name") or key.title(), "kind": kind}
        for k in ("workspace", "model", "permissions", "role"):
            if entry.get(k):
                member[k] = entry[k]
        out.append(member)
    return out


def find(members: List[dict], name: str) -> Optional[dict]:
    wanted = slug(name)
    for member in members:
        if slug(member.get("name", "")) == wanted:
            return member
    # "Claude" finds the member called "Claude Code"; failing that, a kind's only member
    for close in ([m for m in members if slug(m.get("name", "")).startswith(wanted + "_")],
                  [m for m in members if slug(m.get("kind", "")) == wanted]):
        if len(close) == 1:
            return close[0]
    return None


def add_member(config: dict, name: str, kind: Optional[str] = None, path: Optional[Path] = None,
               root: Optional[Path] = None, **settings) -> dict:
    """Add a member to the team file (creating it from the current team first).
    Returns the member's resolved entry. Raises TeamError with the reason when
    the name, kind or settings will not work."""
    members = [dict(m) for m in current_members(config, path)]
    kind = KIND_ALIASES.get(str(kind or slug(name)).lower(), str(kind or slug(name)).lower())
    if kind not in KINDS:
        raise TeamError(f'Say what kind of assistant "{name}" is: {", ".join(KINDS)}.')
    if any(slug(m.get("name", "")) == slug(name) for m in members):
        raise TeamError(f"{name} is already on the team.")
    member = {"name": name.strip(), "kind": kind}
    member.update({k: v for k, v in settings.items() if v not in (None, "")})
    if member.get("permissions") not in (None, "readonly", "full"):
        raise TeamError("permissions must be readonly or full.")
    folder = member.get("folder")
    if folder and not Path(os.path.expanduser(folder)).is_dir():
        raise TeamError(f"The folder {folder} does not exist.")
    program = missing_program({"kind": kind, "cli_cmd": (templates(config).get(kind) or ("", {}))[1].get("cli_cmd")})
    if program:
        raise TeamError(f"{name} needs the {program} command, which is not installed on this machine. "
                        f"Install it{install_hint(kind)}, sign in, then add the member again.")
    members.append(member)
    check_voices([member], config, root)
    resolved = resolve(members, config, root)   # validates the whole team
    write_team(members, path)
    return list(resolved.values())[-1]


def set_member(config: dict, name: str, path: Optional[Path] = None, root: Optional[Path] = None,
               **settings) -> dict:
    """Change settings of one member in the team file (creating the file from
    the current team first). A setting given as None goes back to its default.
    Returns the member's resolved entry."""
    members = [dict(m) for m in current_members(config, path)]
    member = find(members, name)
    if member is None:
        names = ", ".join(m.get("name", "?") for m in members) or "nobody"
        raise TeamError(f"There is no team member called {name}. On the team: {names}.")
    for key, value in settings.items():
        if key not in MEMBER_KEYS or key in ("name", "kind"):
            raise TeamError(f"{key} cannot be changed this way.")
        if value is None:
            member.pop(key, None)
        else:
            member[key] = value
    check_voices([member], config, root)
    resolved = resolve(members, config, root)   # validates the whole team
    write_team(members, path)
    return list(resolved.values())[members.index(member)]


def remove_member(config: dict, name: str, path: Optional[Path] = None) -> dict:
    members = [dict(m) for m in current_members(config, path)]
    member = find(members, name)
    if member is None:
        names = ", ".join(m.get("name", "?") for m in members) or "nobody"
        raise TeamError(f"There is no team member called {name}. On the team: {names}.")
    if len(members) == 1:
        raise TeamError(f"{member['name']} is the only one on the team; add someone else first.")
    members.remove(member)
    groups = {name: [n for n in names if find([member], n) is None] for name, names in read_groups(path).items()}
    write_team(members, path, groups={name: names for name, names in groups.items() if names})
    return member


def set_group(config: dict, name: str, names: List[str], path: Optional[Path] = None,
              root: Optional[Path] = None) -> Optional[dict]:
    """Make the group `name` these members, or delete it when `names` is empty.
    Returns the resolved group, or None when it was deleted."""
    members = [dict(m) for m in current_members(config, path)]
    groups = read_groups(path)
    existing = next((g for g in groups if slug(g) == slug(name)), None)
    if not names:
        if existing is None:
            raise TeamError(f'There is no group called {name}.')
        del groups[existing]
        write_team(members, path, groups=groups)
        return None
    if existing is not None:
        del groups[existing]
    groups[name.strip()] = [str(n) for n in names]
    resolved = resolve_groups(groups, resolve(members, config, root), config)   # validates
    write_team(members, path, groups=groups)
    return resolved[f"group:{slug(name)}"]


def replace_team(config: dict, members: List[dict], groups: Optional[Dict[str, List[str]]] = None,
                 path: Optional[Path] = None, root: Optional[Path] = None) -> Dict[str, dict]:
    """Make the team file exactly these members, for a program that edits the
    whole team at once. Every member is held to what `add_member` asks of one,
    and nothing is written unless all of it holds. groups=None keeps the
    file's groups, less anyone who left. Returns the resolved team."""
    if not isinstance(members, list) or not members or not all(isinstance(m, dict) for m in members):
        raise TeamError("The team needs at least one member, each with a name and a kind.")
    before = {slug(m.get("name", "")) for m in current_members(config, path)}
    kinds = templates(config)
    clean = []
    for raw in members:
        member = {k: v for k, v in raw.items() if v not in (None, "")}
        name = member.get("name")
        if not isinstance(name, str) or not name.strip():
            raise TeamError("A team member has no name.")
        member["name"] = name = name.strip()
        for key in _TEXT_KEYS:
            if key in member and not isinstance(member[key], str):
                raise TeamError(f"{name}: {key} must be text.")
        for key in ("wake_words", "phonetic_variants"):
            if key in member and not (isinstance(member[key], list) and member[key]
                                      and all(isinstance(w, str) and w.strip() for w in member[key])):
                raise TeamError(f"{name}: {key} must be a list of phrases.")
        if member.get("permissions") not in (None, "readonly", "full"):
            raise TeamError(f"{name}: permissions must be readonly or full.")
        folder = member.get("folder") or member.get("workspace")
        if folder and not Path(os.path.expanduser(folder)).is_dir():
            raise TeamError(f"{name}: the folder {folder} does not exist.")
        kind = str(member.get("kind") or slug(name)).lower()
        kind = KIND_ALIASES.get(kind, kind)
        if kind in KINDS and slug(name) not in before:
            program = missing_program({"kind": kind, "cli_cmd": member.get("cli_cmd")
                                       or (kinds.get(kind) or ("", {}))[1].get("cli_cmd")})
            if program:
                raise TeamError(f"{name} needs the {program} command, which is not installed on this machine. "
                                f"Install it{install_hint(kind)}, sign in, then add the member again.")
        clean.append({k: member[k] for k in ("name", "kind") if k in member}
                     | {k: v for k, v in member.items() if k not in ("name", "kind")})
    check_voices(clean, config, root)
    resolved = resolve(clean, config, root)   # validates the whole team
    if all(missing_program(entry) for entry in resolved.values()):
        raise TeamError("Nobody on that team can run on this machine.")
    if groups is None:
        kept = {name: [n for n in names if find(clean, n) is not None] for name, names in read_groups(path).items()}
        groups = {name: names for name, names in kept.items() if names}
    elif not isinstance(groups, dict) or not all(
            isinstance(names, list) and all(isinstance(n, str) for n in names) for names in groups.values()):
        raise TeamError("Groups must map each group name to a list of member names.")
    else:
        groups = {str(name).strip(): list(names) for name, names in groups.items()}
    resolve_groups(groups, resolved, config)   # validates
    write_team(clean, path, groups=groups)
    return resolved
