"""
Working together ("Hey team, work together to make ..."): one member leads,
gives every member a part, each member sees what the others handed in, and the
lead checks the work and delivers one result.

A job runs in steps. The lead's plan puts each part in a step; members in one
step work at the same time, and a later step is given everything from the
steps before it. When all parts are in, the lead either hands over the result
or sends parts back for another round.

Everything is kept on a board: the job, the plan, each member's work, anything
the user adds while the team is busy, and the result. The board is a folder on
this machine (board.md, and result.md at the end) that every member is told
about, so members that can write files have one place to hand them over.

This module holds no microphone, voice or assistant code. The caller supplies
`ask` (put a prompt to a member) and `say` (speak a line in a member's voice).
"""
import logging
import os
import queue
import re
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# How much of one member's work is quoted to the others; the board file has all of it
QUOTE_CHARS = 6000
# How much of a hand-in is spoken when a member did not give a spoken line
SPOKEN_SENTENCES = 2
SPOKEN_WORDS = 60
# Why a part was left out when the user would not wait for it
SKIPPED = "skipped by the user"

_POLITE = re.compile(
    r"^(?:(?:ok(?:ay)?|so|now|alright|all right|please|hey|guys|everybody|everyone|all of you|you all|team"
    r"|can you|could you|would you|will you|i want you to|i need you to|i'd like you to|i would like you to"
    r"|i want you all to|i need you all to|let's|lets|let us|we need to|we should|go ahead and)[ ,]+)+")
_QUESTION = re.compile(r"^(?:how|why|what|when|where|who|which|do|does|did|is|are|was|were|should|has|have)\b")
_TOGETHER = re.compile(
    r"\b(?:work(?:ing)? together|team up|collaborat(?:e|ing)|join forces|work(?:ing)? as (?:a|one) team"
    r"|as a team|(?:team|group) project|together (?:make|build|write|create|produce|plan|design|come up with))\b"
    r"|^(?:new )?project\b")
_LEAD = (
    re.compile(r"\b(?:with|have|let|make) (?P<who>[a-z0-9' ]{2,30}?) (?:lead(?:ing)?|coordinat(?:e|ing)|"
               r"in charge|as (?:the )?(?:lead|leader|coordinator)|the (?:lead|leader|coordinator)|run(?:ning)? it|"
               r"take the lead|taking the lead|direct(?:ing)?)\b"),
    re.compile(r"\bled by (?P<who>[a-z0-9' ]{2,30}?)(?:$| and | to | on )"),
    re.compile(r"\b(?P<who>[a-z0-9' ]{2,30}?) (?:you(?: are|'re)? |can |will |should |is |"
               r"takes? |gets? to )?(?:leads?|coordinates?|in charge|the lead|the leader|the coordinator|"
               r"runs? it|directs?)\b"),
)


def _plain(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9' ]", " ", (text or "").lower()).split())


def request(prompt: str, spoken_names: Optional[Dict[str, str]] = None) -> Optional[Tuple[str, Optional[str]]]:
    """(job, lead) when the words ask the team to work on something together,
    else None. `spoken_names` maps what a member is called out loud ("claude",
    "claude code") to its key; lead is the key of a member named as the one in
    charge ("with Claude leading", "Grok, you coordinate"), or None."""
    said = _plain(prompt)
    opening = _POLITE.sub("", said)
    if not said or _QUESTION.match(opening) or not _TOGETHER.search(said):
        return None
    lead = None
    names = {_plain(name): key for name, key in (spoken_names or {}).items() if _plain(name)}
    for pattern in _LEAD:
        for found in pattern.finditer(said):
            words = found.group("who").split()
            # The name is the end of what was caught: "then have grok" -> "grok"
            for start in range(len(words)):
                lead = names.get(" ".join(words[start:]))
                if lead:
                    break
            if lead:
                break
        if lead:
            break
    return (prompt or "").strip(), lead


@dataclass
class Member:
    key: str
    name: str
    about: str = ""            # what kind of assistant it is
    role: str = ""             # its standing role from the team file
    can_write: bool = False    # may put files in the job's folder
    abilities: str = ""        # what it can do here, in words for the lead
    folder: str = ""           # where it works, when it has a folder of its own


@dataclass
class Assignment:
    step: int
    member: str
    role: str
    task: str
    round: int = 1             # 2 and up: a part the lead sent back


@dataclass
class Contribution:
    member: str
    role: str
    task: str
    spoken: str
    work: str
    round: int
    failed: str = ""           # why the member could not do its part, else ""


@dataclass
class Board:
    job: str
    lead: str = ""
    plan: List[Assignment] = field(default_factory=list)
    work: List[Contribution] = field(default_factory=list)
    notes: List[Tuple[float, str]] = field(default_factory=list)   # (when, what the user added)
    result: str = ""
    summary: str = ""
    folder: Optional[Path] = None
    finished: bool = False


def split_sentences(text: str) -> List[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", " ".join((text or "").split())) if s]


def spoken_part(text: str) -> str:
    """A short spoken line from text that came without one."""
    out = " ".join(split_sentences(text)[:SPOKEN_SENTENCES])
    words = out.split()
    return out if len(words) <= SPOKEN_WORDS else " ".join(words[:SPOKEN_WORDS]) + "..."


_DIVIDER = re.compile(r"^\s*-{3,}\s*$")
_FENCE = re.compile(r"^\s*```")


def split_hand_in(reply: str) -> Tuple[str, str]:
    """(spoken line, work in full) from a member's reply: the spoken line,
    a line of dashes, then the work. A reply without the dashes is all work,
    and its opening sentences are what gets spoken."""
    lines = (reply or "").strip().splitlines()
    for i, line in enumerate(lines[:12]):
        if _DIVIDER.match(line):
            spoken = " ".join(" ".join(lines[:i]).split())
            work = "\n".join(lines[i + 1:]).strip()
            if spoken and work:
                # Some assistants put what they said while working in front of
                # the line they were asked for; the line itself comes last
                sentences = split_sentences(spoken)
                if len(sentences) > SPOKEN_SENTENCES + 1:
                    spoken = " ".join(sentences[-SPOKEN_SENTENCES:])
                return (spoken if len(spoken.split()) <= SPOKEN_WORDS else spoken_part(spoken)), work
            if work or spoken:
                return spoken_part(work or spoken), work or spoken
    text = "\n".join(lines).strip()
    return spoken_part(text), text


_LABEL = r"^[\s>*_#-]*{word}[*_]*\s*:[*_]*\s*(.*)$"
_SAY = re.compile(_LABEL.format(word="say"), re.I)
_RESULT = re.compile(_LABEL.format(word="result"), re.I)


def _plan_line(line: str, members: Dict[str, Member]) -> Optional[Assignment]:
    """`2 | Grok | writer | write the logline`, with or without the step."""
    body = line.strip().strip("|").strip()
    body = re.sub(r"^[-*•]\s+", "", body)
    cells = [c.strip().strip("*_`").strip() for c in body.split("|")]
    if len(cells) < 3:
        return None
    step = 1
    numbered = re.match(r"^(?:step\s*)?(\d{1,2})[.)]?$", cells[0], re.I)
    if numbered:
        step, cells = max(1, int(numbered.group(1))), cells[1:]
    if len(cells) < 2:
        return None
    key = find_member(cells[0], members)
    if key is None:
        return None
    role, task = (cells[1], " | ".join(cells[2:])) if len(cells) >= 3 else ("", cells[1])
    if not task.strip():
        return None
    return Assignment(step, key, role.strip(), task.strip())


def find_member(text: str, members: Dict[str, Member]) -> Optional[str]:
    """The member a name in the lead's plan means: its name, its key, or the
    first word of its name ("Claude" for "Claude Code")."""
    said = _plain(text)
    if not said:
        return None
    for key, member in members.items():
        if said in (_plain(member.name), _plain(key)):
            return key
    for key, member in members.items():
        name = _plain(member.name)
        if name.split()[:1] == said.split()[:1] or said.startswith(name) or name.startswith(said):
            return key
    return None


def parse_lead(reply: str, members: Dict[str, Member]) -> Tuple[str, List[Assignment], Optional[str]]:
    """(spoken line, parts handed out, result) from the lead's reply. The
    result is None when the reply has no RESULT: section."""
    spoken: List[str] = []
    plan: List[Assignment] = []
    result: Optional[List[str]] = None
    in_say = False
    for line in (reply or "").strip().splitlines():
        if result is not None:
            result.append(line)
            continue
        found = _RESULT.match(line)
        if found:
            result, in_say = [found.group(1)], False
            continue
        found = _SAY.match(line)
        if found:
            spoken, in_say = [found.group(1)], True
            continue
        part = _plan_line(line, members) if "|" in line else None
        if part:
            plan.append(part)
            in_say = False
        elif in_say and line.strip() and not _FENCE.match(line):
            spoken.append(line.strip())
        elif not line.strip():
            in_say = False
    text = None if result is None else "\n".join(result).strip()
    return " ".join(" ".join(spoken).split()), plan, text


def spoken_list(items) -> str:
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1] if items else "nobody"


def new_folder(job: str, root: Optional[Path] = None) -> Path:
    """A folder for one job's board, named by the time and the job's first words."""
    state = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state")
    root = Path(root).expanduser() if root else state / "mcbeak" / "projects"
    words = "-".join(_plain(job).replace("'", "").split()[:6]) or "job"
    folder = root / f"{time.strftime('%Y-%m-%d_%H%M%S')}-{words[:48]}"
    folder.mkdir(parents=True, exist_ok=True)
    try:
        folder.chmod(0o700)  # it holds what was said, like the log
    except OSError:
        pass
    return folder


class Project:
    """One job worked on by the team. run() blocks until it is done or cancelled."""

    def __init__(self, job: str, members: List[Member], lead: str,
                 ask: Callable[[str, str], Tuple[str, Optional[str]]],
                 say: Callable[[str, str], None],
                 folder: Optional[Path] = None, context=None, max_rounds: int = 2,
                 on_event: Optional[Callable[..., None]] = None,
                 on_failed: Optional[Callable[[str, str], None]] = None,
                 on_skip: Optional[Callable[[str], None]] = None):
        """ask(member key, prompt) returns (reply, why it failed or None), with
        an empty reply when the job was cancelled. say(member key, text) speaks
        a line in that member's voice ("" for the app's own) and returns when
        it has been spoken. max_rounds counts the first round of work.
        on_skip(member key) must make that member's ask() return now."""
        self.members = {m.key: m for m in members}
        self.board = Board(job=job.strip(), lead=lead, folder=folder)
        self.ask, self._say = ask, say
        self.context = context
        self.max_rounds = max(1, int(max_rounds))
        self.on_event = on_event or (lambda kind, **fields: None)
        self.on_failed = on_failed or (lambda member, reason: None)
        self.on_skip = on_skip or (lambda member: None)
        self._working: set = set()
        self._skipped: set = set()
        self._lock = threading.RLock()
        self._lines: "queue.Queue" = queue.Queue()
        self._speaker: Optional[threading.Thread] = None
        self.stage = "planning"

    # -- what the caller may touch while it runs -----------------------------
    def add_note(self, text: str, to: str = ""):
        """Something the user said to the team while it was working. Members
        who have not started their part yet are given it, and so is the lead."""
        text = " ".join((text or "").split())
        if not text:
            return
        with self._lock:
            self.board.notes.append((time.time(), f"(to {to}) {text}" if to else text))
        self._write()
        self.on_event("note", text=text, to=to)

    def skip(self, member: str) -> bool:
        """Stop waiting for a member that is working on a part now: its part
        is left out and the job goes on. False when it is not working."""
        with self._lock:
            if member not in self._working or member in self._skipped:
                return False
            self._skipped.add(member)
        self.on_skip(member)
        return True

    def working(self) -> List[str]:
        """The members working on a part right now."""
        with self._lock:
            return sorted(self._working)

    def _ask(self, member: str, prompt: str) -> Tuple[str, Optional[str]]:
        with self._lock:
            self._working.add(member)
        try:
            reply, failed = self.ask(member, prompt)
        finally:
            with self._lock:
                self._working.discard(member)
                skipped = member in self._skipped
                self._skipped.discard(member)
        return ("", SKIPPED) if skipped else (reply, failed)

    def hush(self):
        """Drop the lines waiting to be spoken (the user started talking)."""
        while True:
            try:
                self._lines.get_nowait()
            except queue.Empty:
                return

    @property
    def cancelled(self) -> bool:
        return bool(self.context and self.context.cancelled.is_set())

    # -- speaking without holding up the work ---------------------------------
    def say(self, member: str, text: str):
        if text and not self.cancelled:
            self._lines.put((member, text))

    def _speak_lines(self):
        while True:
            item = self._lines.get()
            if item is None:
                return
            if self.cancelled:
                continue
            try:
                self._say(*item)
            except Exception:
                logger.exception("Could not speak a line of the job")

    # -- prompts ---------------------------------------------------------------
    def _name(self, key: str) -> str:
        return self.members[key].name if key in self.members else key

    def _intro(self, key: str) -> str:
        me = self.members[key]
        others = spoken_list(m.name for k, m in self.members.items() if k != key)
        lead = "You are leading" if key == self.board.lead else f"{self._name(self.board.lead)} is leading"
        lines = [f"You are {me.name}, working with {others} on a job the user gave the whole team out loud. {lead}."]
        if me.role:
            lines.append(f"Your standing role on this team: {me.role}")
        lines.append(f"\nThe job: {self.board.job}")
        return "\n".join(lines)

    def _roster(self) -> str:
        lines = []
        for member in self.members.values():
            can = member.abilities or (
                "can change files and run commands" if member.can_write
                else "read-only here: it can read and think, but cannot change files or run commands")
            parts = [p for p in (member.about, can, member.folder and f"works in {member.folder}",
                                 member.role and f"standing role: {member.role}") if p]
            lines.append(f"- {member.name}: {'; '.join(parts)}")
        return "\n".join(lines)

    def _plan_text(self) -> str:
        lines, round_no = [], 1
        for a in self.board.plan:
            if a.round != round_no:
                round_no = a.round
                lines.append("Sent back by the lead for another pass:")
            lines.append(f"{a.step}. {self._name(a.member)}{f' ({a.role})' if a.role else ''}: {a.task}")
        return "\n".join(lines)

    def _work_text(self, limit: int = QUOTE_CHARS) -> str:
        blocks = []
        for c in self.board.work:
            title = f"## {self._name(c.member)}{f' ({c.role})' if c.role else ''}\nPart: {c.task}\n"
            if c.failed:
                blocks.append(f"{title}\nCould not do this part: {c.failed}")
                continue
            work = c.work
            if limit and len(work) > limit:
                work = work[:limit].rstrip() + "\n[cut here; the whole of it is in board.md]"
            blocks.append(f"{title}\n{work}")
        return "\n\n".join(blocks)

    def _notes_text(self) -> str:
        with self._lock:
            notes = [text for _when, text in self.board.notes]
        return "\n".join(f"- {text}" for text in notes)

    def _shared(self, key: str) -> str:
        if not self.board.folder:
            return ""
        if self.members[key].can_write:
            return (f"\nThe team's folder for this job: {self.board.folder} (board.md there holds everything so "
                    "far). Put files you make for this job there, and name them in your reply.")
        return (f"\nThe team keeps this job in {self.board.folder}. You cannot write there in this session, so "
                "put your work in your reply; everything you need from the others is quoted here.")

    def plan_prompt(self) -> str:
        return "\n".join([
            self._intro(self.board.lead),
            "\nThe team, you included:",
            self._roster(),
            "\nSplit the job so that each member has one part that suits what it can do, and order the parts so "
            "that a member who needs someone else's work comes after it. Give yourself a part too when that "
            "helps. You will also check the work at the end and hand over the result. Leave a member out only "
            "when there is truly nothing for it to do. Keep the plan as small as the job allows: one part each, "
            "and no part that only repeats another.",
            self._shared(self.board.lead),
            "\nReply in exactly this shape, with nothing before or after it:",
            "SAY: one to three short sentences to be spoken aloud, telling the user and the team who does what",
            "1 | member name | role in two or three words | what to do, with everything that member needs to know",
            "1 | member name | role | what to do",
            "2 | member name | role | what to do",
            "\nThe number is the step. Members in the same step work at the same time and do not see each "
            "other's work; a later step is given everything from the steps before it.",
        ])

    def part_prompt(self, part: Assignment) -> str:
        lines = [self._intro(part.member), "\nWho does what:", self._plan_text(),
                 f"\nYour part{f', as {part.role}' if part.role else ''}: {part.task}"]
        done = self._work_text()
        if done:
            lines += ["\nThe work handed in so far:", done]
        notes = self._notes_text()
        if notes:
            lines += ["\nThe user added while the team was working:", notes]
        lines += [
            self._shared(part.member),
            "\nDo your part now. Build on the others' work and do not redo theirs. If your part needs something "
            "you cannot do in this session, say exactly what is missing instead of pretending it is done.",
            "\nReply in this shape:",
            "one or two short sentences to be spoken aloud to the team, saying what you did",
            "---",
            "your work in full: the text itself, or the paths of the files you made",
        ]
        return "\n".join(lines)

    def review_prompt(self, rounds_left: int) -> str:
        lines = [self._intro(self.board.lead), "\nWho did what:", self._plan_text(),
                 "\nEveryone has handed in. The work:", self._work_text()]
        notes = self._notes_text()
        if notes:
            lines += ["\nThe user added while the team was working:", notes]
        lines += [self._shared(self.board.lead),
                  "\nCheck the work against the job, then reply in this shape, with nothing before it:",
                  "SAY: one to three short sentences to be spoken aloud, telling the user what the team made",
                  "RESULT:",
                  "the finished piece in full, put together from the team's work (or the paths of the files)"]
        if rounds_left > 0:
            lines += [
                "\nOnly if a part is missing or wrong enough that the job is not done, send it back instead: "
                "reply with the SAY: line (say what is being redone) followed by lines in the shape of your plan, "
                "`step | member name | role | what to do`, for just the parts that need more work, and no RESULT:.",
            ]
        else:
            lines.append("\nThere is no time for another round: hand over the best result the work allows, and "
                         "say plainly in it what is still missing.")
        return "\n".join(lines)

    # -- the board file --------------------------------------------------------
    def board_text(self) -> str:
        board = self.board
        out = ["# Team job", "", board.job, "", f"Lead: {self._name(board.lead)}"]
        if board.plan:
            out += ["", "## Who does what", "", self._plan_text()]
        with self._lock:
            notes = list(board.notes)
        if notes:
            out += ["", "## Added by the user while the team was working", ""]
            out += [f"- {time.strftime('%H:%M:%S', time.localtime(when))} {text}" for when, text in notes]
        if board.work:
            out += ["", "# Work", "", self._work_text(limit=0)]
        if board.finished:
            out += ["", "# Result", "", board.result or "(the lead handed over no result)"]
        return "\n".join(out) + "\n"

    def _write(self):
        folder = self.board.folder
        if not folder:
            return
        with self._lock:
            try:
                tmp = folder / "board.md.tmp"
                tmp.write_text(self.board_text(), encoding="utf-8")
                os.replace(tmp, folder / "board.md")
                if self.board.finished and self.board.result:
                    (folder / "result.md").write_text(self.board.result + "\n", encoding="utf-8")
            except OSError as err:
                logger.warning(f"Could not write the job's board in {folder}: {err}")

    # -- running it -------------------------------------------------------------
    def _ask_lead(self, prompt: str) -> Tuple[str, Optional[str]]:
        self.on_event("working", member=self.board.lead, role="lead", task=self.stage)
        return self._ask(self.board.lead, prompt)

    def _plan(self) -> str:
        """Get the plan from the lead; another member takes over when the lead
        cannot answer. Returns the line to speak."""
        order = [self.board.lead] + [k for k in self.members if k != self.board.lead]
        for key in order:
            self.board.lead = key
            reply, failed = self._ask_lead(self.plan_prompt())
            if self.cancelled:
                return ""
            if failed or not reply.strip():
                if failed != SKIPPED:
                    self.on_failed(key, failed or "no answer")
                logger.warning(f"{key} could not lead the job: {failed or 'no answer'}")
                continue
            spoken, plan, _result = parse_lead(reply, self.members)
            if not plan:
                logger.warning(f"{key} gave no plan that could be read; every member takes a part in turn")
                plan = self._fallback_plan()
                spoken = ""
            self.board.plan = plan
            return spoken or self._plan_line()
        self.board.lead = order[0]
        return ""

    def _fallback_plan(self) -> List[Assignment]:
        """One member after another, so each sees what is already taken."""
        others = [k for k in self.members if k != self.board.lead] or [self.board.lead]
        return [Assignment(i + 1, key, self.members[key].role or "",
                           "Take the part of this job that suits you best and that nobody has done yet, "
                           "say which part you took, and do it.")
                for i, key in enumerate(others)]

    def _plan_line(self) -> str:
        parts = [f"{self._name(a.member)} {'is ' + a.role if a.role else 'has a part'}" for a in self.board.plan]
        return f"Here is the plan. {spoken_list(parts)}."

    def _do_part(self, part: Assignment, round_no: int, prompt: str) -> Contribution:
        self.on_event("working", member=part.member, role=part.role, task=part.task)
        try:
            reply, failed = self._ask(part.member, prompt)
        except Exception as err:  # one member failing must not stop the job
            logger.exception(f"{part.member} failed on its part")
            reply, failed = "", str(err)[:200]
        if not failed and not reply.strip() and not self.cancelled:
            failed = "no answer"
        if failed:
            return Contribution(part.member, part.role, part.task, "", "", round_no, failed=failed)
        spoken, work = split_hand_in(reply)
        return Contribution(part.member, part.role, part.task, spoken, work, round_no)

    def _hand_in(self, done: Contribution):
        if self.cancelled:
            return
        with self._lock:
            self.board.work.append(done)
        self._write()
        if done.failed:
            if done.failed != SKIPPED:
                self.on_failed(done.member, done.failed)
            self.on_event("failed", member=done.member, role=done.role, reason=done.failed)
            self.say("", f"Going on without {self._name(done.member)}." if done.failed == SKIPPED
                     else f"{self._name(done.member)} could not do its part.")
            return
        self.on_event("handed_in", member=done.member, role=done.role, task=done.task,
                      spoken=done.spoken, work=done.work)
        self.say(done.member, done.spoken)

    def _work(self, plan: List[Assignment], round_no: int):
        for step in sorted({a.step for a in plan}):
            parts = [a for a in plan if a.step == step]
            if self.cancelled:
                return
            self.stage = f"round {round_no}, step {step}"
            # Written before any of the step's work exists, so the members of
            # one step all start from the same board
            prompts = [self.part_prompt(part) for part in parts]
            if len(parts) == 1:
                self._hand_in(self._do_part(parts[0], round_no, prompts[0]))
                continue
            pool = ThreadPoolExecutor(max_workers=len(parts), thread_name_prefix="part")
            pending = {pool.submit(self._do_part, part, round_no, prompt) for part, prompt in zip(parts, prompts)}
            try:
                while pending and not self.cancelled:
                    finished, pending = wait(pending, timeout=0.1, return_when=FIRST_COMPLETED)
                    for future in finished:
                        self._hand_in(future.result())
            finally:
                pool.shutdown(wait=False, cancel_futures=True)

    def run(self) -> Board:
        board = self.board
        self._speaker = threading.Thread(target=self._speak_lines, name="job-speech", daemon=True)
        self._speaker.start()
        try:
            self.on_event("started", lead=board.lead, job=board.job,
                          folder=str(board.folder) if board.folder else "")
            self._write()
            # Said at once: the lead's plan can take a minute, and until then
            # nothing else tells the user the job was understood
            self.say("", f"Working on it together. {self._name(board.lead)} leads.")
            spoken = self._plan()
            if self.cancelled:
                return board
            if not board.plan:
                self.say("", "Nobody on the team could take the lead, so the job did not start.")
                return board
            self._write()
            self.on_event("plan", lead=board.lead, spoken=spoken,
                          plan=[{"step": a.step, "member": a.member, "role": a.role, "task": a.task}
                                for a in board.plan])
            self.say(board.lead, spoken)
            plan = board.plan
            for round_no in range(1, self.max_rounds + 1):
                self._work(plan, round_no)
                if self.cancelled:
                    return board
                self.stage = "checking the work"
                reply, failed = self._ask_lead(self.review_prompt(self.max_rounds - round_no))
                if self.cancelled:
                    return board
                if failed or not reply.strip():
                    if failed != SKIPPED:
                        self.on_failed(board.lead, failed or "no answer")
                    board.summary = (f"{self._name(board.lead)} could not put the result together. "
                                     "Everyone's work is on the board.")
                    board.result = self._work_text(limit=0)
                    break
                spoken, again, result = parse_lead(reply, self.members)
                if again and result is None and round_no < self.max_rounds:
                    for part in again:
                        part.round = round_no + 1
                    plan = again
                    board.plan = board.plan + again
                    self._write()
                    self.on_event("plan", lead=board.lead, spoken=spoken, again=True,
                                  plan=[{"step": a.step, "member": a.member, "role": a.role, "task": a.task}
                                        for a in again])
                    self.say(board.lead, spoken or "Some parts are going back for another pass.")
                    continue
                if result is None:
                    # No RESULT: section; the reply itself is the result
                    body = "\n".join(l for l in reply.strip().splitlines() if not _SAY.match(l)).strip()
                    result = body or reply.strip()
                board.result = result
                board.summary = spoken or spoken_part(result)
                break
            board.finished = True
            self.stage = "done"
            self._write()
            self.on_event("finished", lead=board.lead, spoken=board.summary, result=board.result,
                          folder=str(board.folder) if board.folder else "")
            self.say(board.lead, board.summary)
            return board
        finally:
            self._lines.put(None)
            # Let the last lines be spoken before run() returns
            while self._speaker.is_alive() and not self.cancelled:
                self._speaker.join(0.1)
