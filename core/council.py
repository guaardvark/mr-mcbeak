"""
Group conversation ("Hey team ..."): one spoken question goes to every member,
each member sees what the others said recently, and the replies are spoken one
after another in each member's own voice.
"""
import logging
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

SPOKEN_HINT = (
    "You are speaking out loud in a voice conversation. Answer in at most three "
    "short spoken sentences. Do not narrate tools, subagents, or your process.\n\n"
)
# The same hint for assistants that take it as a system prompt, so it is said
# once per conversation instead of in front of every question
SPOKEN_SYSTEM = (
    "You are {name}, speaking out loud in a voice conversation. It runs through Mr. McBeak, a "
    "program on the user's own computer that listens to the microphone, sends you what was said "
    "as text and reads your reply aloud in a synthetic voice; you are not in a voice mode of "
    "your own app. The user's words reach you "
    "through speech recognition, so a word may be misheard (\"three plus three\" arriving as "
    "\"Street Plus 3\"); go by what they most likely meant. Answer in at most three short "
    "spoken sentences unless the message asks for something else. Plain sentences only: no "
    "lists, no markdown. Do not narrate tools, subagents, or your process."
)


# How a member opens its reply in a team conversation, so the listener knows
# whose voice it is. They are used in rotation; one opening every time sounds
# like an announcer reading the team out, not like the team talking.
LEAD_INS = ("{name} here.", "{name} speaking.", "This is {name}.", "{name}.")
_LEAD_IN_SHAPES = ("{name} here", "{name} speaking", "this is {name}", "{name} says:", "{name}")


def with_lead_in(name: str, text: str, turn: int = 0) -> str:
    """`text` with the member's name in front, in the `turn`-th form. A reply
    that already opens with the name ("Grok here, ...") is left as it is."""
    opening = text.lstrip().lower()
    if any(opening.startswith(part) for part in {name.lower(), name.split()[0].lower(), f"this is {name.split()[0].lower()}"}):
        return text
    return f"{LEAD_INS[turn % len(LEAD_INS)].format(name=name)} {text}"


def without_lead_in(name: str, text: str) -> str:
    """`text` as the member said it, with the name put in front by
    with_lead_in (or by older versions, "<name> says:") taken off."""
    for shape in _LEAD_IN_SHAPES:
        lead = shape.format(name=name)
        if text.lower().startswith(lead.lower()):
            rest = text[len(lead):]
            if lead.endswith(":") or rest[:1] == ".":
                return rest.lstrip(". ")
    return text


def build_prompt(prompt: str, assistant_id: str, display_name: str, transcript: str,
                 participants: List[str], council: bool = False, max_sentences: int = 3,
                 tone: str = "", hint: bool = True, role: str = "", in_turn: bool = False) -> str:
    """Wrap the user's words with the spoken-reply hint, the shared transcript
    and, when the tone model heard something clear, a note on the tone of voice.
    hint=False for an assistant that already has the hint as its system prompt;
    role is the member's standing brief from the team file; in_turn when the
    members answer one after another and this one hears those before it."""
    parts = []
    if council:
        others = ", ".join(p for p in participants if p != display_name) or "nobody else"
        parts.append(
            f"You are {display_name}, one voice in a spoken group conversation with the user and {others}. "
            f"Answer as yourself in at most {max_sentences} short spoken sentences; you may agree or "
            "disagree with the others by name. Do not narrate tools, subagents, or your process.\n"
        )
        if in_turn:
            parts.append("The team answers in turn, and anyone who answered this question before you is in the "
                         "conversation below. Say what you add or where you differ; when they have covered it, "
                         "agree in a few words and do not repeat them.\n")
    elif hint:
        parts.append(SPOKEN_HINT)
    if role and (council or hint):
        parts.append(f"Your role on this team: {role}\n")
    if tone:
        parts.append(f"(Tone of voice, read from the audio by a local model and sometimes wrong: the user {tone}. "
                     "Let it shape your manner; do not mention it unless asked.)\n")
    if transcript:
        parts.append("Recent conversation (other participants; your own turns are in your session):\n"
                     f"{transcript}\n")
    if transcript and not council:
        # The name the user called is not in `prompt`; without it, a question that
        # follows someone else's exchange reads as meant for them
        parts.append(f"User, to you ({display_name}): {prompt}")
    else:
        parts.append(f"User: {prompt}" if (council or (role and hint)) else prompt)
    return "\n".join(parts)


def run_council(
    prompt: str,
    members: List[str],
    display_names: Dict[str, str],
    dispatch: Callable[[str, str], Tuple[str, str, int]],
    transcript_for: Callable[[str], str],
    parallel: bool = True,
    context=None,
    reply_order: str = "completion",
    on_reply: Optional[Callable[[str, str, str, int], None]] = None,
    tone: str = "",
    roles: Optional[Dict[str, str]] = None,
    on_answer: Optional[Callable[[str, Tuple[str, str, int]], None]] = None,
) -> List[Tuple[str, str]]:
    """
    Ask every member the same question. Return replies in playback order.

    Parallel: everyone is asked at once from the same snapshot of the
    conversation, so no member hears another's answer to this question.

    In turn (parallel=False): members are asked one after another in the order
    given. on_answer(member, result) is called the moment a reply arrives, so a
    caller that records it there lets transcript_for show it to the next
    member. on_reply (the voice) runs on its own thread, so the next member is
    already working while this reply is being spoken.
    """
    names = [display_names.get(m, m.title()) for m in members]

    snapshots = {m: transcript_for(m) for m in members} if parallel else {}

    def ask(member: str) -> Tuple[str, str, int]:
        full = build_prompt(
            prompt, member, display_names.get(member, member.title()),
            snapshots[member] if parallel else transcript_for(member), names, council=True, max_sentences=2,
            tone=tone, role=(roles or {}).get(member, ""), in_turn=not parallel and len(members) > 1,
        )
        try:
            if context and context.cancelled.is_set():
                return "", "en_US-libritts-high.onnx", 0
            return dispatch(member, full, context=context) if context else dispatch(member, full)
        except Exception as err:  # one member failing must not silence the rest
            logger.error(f"Council member {member} failed: {err}", exc_info=True)
            return f"{display_names.get(member, member)} did not answer.", "en_US-libritts-high.onnx", 0

    results: List[Tuple[str, str]] = []

    def deliver(member, result):
        if context and context.cancelled.is_set():
            return
        reply, voice, speaker = result
        results.append((member, reply))
        if on_reply:
            on_reply(member, reply, voice, speaker)

    if parallel and len(members) > 1:
        pool = ThreadPoolExecutor(max_workers=len(members))
        futures = {pool.submit(ask, m): m for m in members}
        pending = set(futures)
        # When each reply arrived, so replies that came in while another was
        # being spoken are still spoken fastest first
        finished = {}
        for future in futures:
            future.add_done_callback(lambda f: finished.setdefault(f, time.monotonic()))
        try:
            ordered = list(futures)
            while pending and not (context and context.cancelled.is_set()):
                candidates = ordered[:1] if reply_order == "member" else list(pending)
                ready = [f for f in candidates if f.done()]
                if not ready:
                    from concurrent.futures import wait, FIRST_COMPLETED
                    wait(candidates, timeout=0.05, return_when=FIRST_COMPLETED)
                    continue
                for future in sorted(ready, key=lambda f: finished.get(f, 0.0))[:1]:
                    pending.remove(future)
                    ordered.remove(future)
                    deliver(futures[future], future.result())
        finally:
            for future in pending:
                future.cancel()
            pool.shutdown(wait=False, cancel_futures=True)
    else:
        spoken: "queue.Queue" = queue.Queue()

        def speak():
            while True:
                item = spoken.get()
                if item is None:
                    return
                deliver(*item)

        voice = threading.Thread(target=speak, name="council-speech", daemon=True)
        voice.start()
        try:
            for member in members:
                if context and context.cancelled.is_set():
                    break
                result = ask(member)
                if context and context.cancelled.is_set():
                    break
                if on_answer:
                    on_answer(member, result)
                spoken.put((member, result))
        finally:
            spoken.put(None)
            while voice.is_alive() and not (context and context.cancelled.is_set()):
                voice.join(0.1)
    return results
