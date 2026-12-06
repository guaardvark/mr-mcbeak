"""
Claude Code CLI Adapter.

A turn is either a fresh `claude -p` that resumes the member's session, or,
once warm() has been called (the listener does this), a message written to one
`claude -p --input-format stream-json` process that stays up between turns.
Measured 2026-11-19 with Haiku on short questions: 1.14 s per turn with a
fresh process, 0.62 s with the process kept alive.
"""
import atexit
import json
import logging
import os
import queue
import shutil
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Optional, Dict, Any
from adapters.base_adapter import BaseAdapter, find_program, stop_tree
from core.approval import rule_prefix, subcommands
from core.council import SPOKEN_SYSTEM
from core.privacy import child_env

logger = logging.getLogger(__name__)

# With full permissions a voice turn runs in Claude Code's auto mode: ordinary
# work goes ahead and its classifier blocks destructive actions. These are held
# for a spoken yes as well (auto mode allows pushing to the working repository,
# and a misheard sentence should not delete or rewrite anything unasked).
CONFIRM_FIRST = [
    "Bash(git push:*)", "Bash(git reset --hard:*)", "Bash(git clean:*)",
    "Bash(git checkout --:*)", "Bash(git restore:*)", "Bash(git branch -D:*)",
    "Bash(git stash drop:*)", "Bash(git rm:*)", "Bash(rm:*)", "Bash(sudo:*)",
]


# How long a turn may be quiet while one of Claude's tools is running. Claude
# Code's own Bash limit is 10 minutes; a subagent can work longer. Chosen, not
# measured.
TOOL_QUIET_SECONDS = 1800


class ClaudeAdapter(BaseAdapter):
    """
    Adapter for Anthropic's Claude Code CLI.
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(name="Claude Code", target_id="claude", config=config)
        self.cli_binary = find_program(config.get("cli_cmd"), "claude")
        # low | medium | high | xhigh | max; unset keeps Claude Code's own default
        self.effort = config.get("effort")
        # MCP servers for voice turns: "all" (Claude Code's normal set), "none", or
        # a list of user-scope server names. Measured 2026-11-10: the full set
        # (cloud connectors plus a local Guaardvark server) added ~1.5 s and ~$0.05
        # to every turn; with "none" a short Opus turn took 2.2 s instead of 3.6 s.
        self.mcp = config.get("mcp", "all")
        self.confirm_first = list(config.get("confirm_first") or CONFIRM_FIRST)
        # Actions refused on the last turn, as [{"tool", "detail"}], and actions
        # the user approved by voice for the next one
        self.last_held = []
        self.approve_next = []
        # keep_alive: false goes back to a fresh process per turn (each kept
        # process holds a few hundred MB; see README)
        self.keep_alive = bool(config.get("keep_alive", True))
        self._warm = False
        self._live = None            # {"proc", "lines", "stderr", "cwd"} of the kept process
        self._live_lock = threading.RLock()
        # The kept-process turn under way: {"live", "pending"}, pending being the
        # words added mid-turn that Claude has not taken in yet
        self._turn = None
        self._turn_lock = threading.Lock()

    # -- the process kept alive between turns ---------------------------------
    def warm(self):
        """Start the long-lived process now, so the first question does not
        wait for it. Without this call every turn is a fresh process."""
        if not self.keep_alive:
            return
        self._warm = True
        atexit.register(self.close)
        self._start_live_soon()

    def close(self):
        """Stop the kept process (the session itself stays on disk)."""
        with self._live_lock:
            live, self._live = self._live, None
        if live and live["proc"].poll() is None:
            stop_tree(live["proc"])

    def _start_live_soon(self):
        threading.Thread(target=self._live_process, name="claude-warm", daemon=True).start()

    def _live_process(self, cwd: Optional[str] = None):
        """The kept process for `cwd`, started if there is none. None when it
        cannot be started."""
        working_dir = cwd or self.workspace or os.getcwd()
        with self._live_lock:
            live = self._live
            if live and live["proc"].poll() is None and live["cwd"] == working_dir:
                return live
            self.close()
            # --replay-user-messages: each message written in is echoed back when
            # Claude takes it in, which tells add_to_turn() words from a new turn
            cmd = [self.cli_binary, "-p", "--input-format", "stream-json", "--output-format", "stream-json",
                   "--verbose", "--include-partial-messages", "--replay-user-messages", *self._turn_flags([])]
            try:
                proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                        text=True, cwd=working_dir, start_new_session=True, env=child_env(), bufsize=1)
            except OSError as err:
                logger.error(f"[{self.name}] Could not start: {err}")
                return None
            live = {"proc": proc, "lines": queue.Queue(), "stderr": [], "cwd": working_dir}
            threading.Thread(target=lambda: ([live["lines"].put(l) for l in proc.stdout], live["lines"].put(None)),
                             daemon=True).start()
            threading.Thread(target=lambda: live["stderr"].append(proc.stderr.read()), daemon=True).start()
            logger.info(f"[{self.name}] Process kept ready (cwd={working_dir}"
                        f"{', resuming its conversation' if self.session_id else ''})")
            self._live = live
            return live

    @staticmethod
    def _write(live, text: str):
        live["proc"].stdin.write(json.dumps({"type": "user", "message": {"role": "user", "content": text}}) + "\n")
        live["proc"].stdin.flush()

    def add_to_turn(self, words: str) -> bool:
        """Give Claude more words while it works. Claude Code takes them in at
        its next step, or answers them right after the reply it is writing; the
        turn under way ends only once they are answered. False when no turn is
        under way in the kept process (the words then wait their turn)."""
        with self._turn_lock:
            turn = self._turn
            if not words or turn is None or turn["live"]["proc"].poll() is not None:
                return False
            try:
                self._write(turn["live"], words)
            except (OSError, ValueError):
                return False
            turn["pending"].append(words)
        logger.info(f"[{self.name}] Added to the turn under way")
        return True

    @staticmethod
    def _echoed(line: str):
        """The text of a message Claude took in, from its --replay-user-messages
        echo, or None."""
        if '"type":"user"' not in line[:40] or '"tool_result"' in line:
            return None
        try:
            message = json.loads(line).get("message")
        except ValueError:
            return None
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, list):
            content = "".join(b.get("text", "") for b in content if isinstance(b, dict))
        return content if isinstance(content, str) else None

    def _execute_live(self, live, prompt: str, context=None, on_text=None) -> Optional[str]:
        """One turn through the kept process. Returns the final result event as
        a JSON line, "" when cancelled, or None when the process could not take
        the turn (the caller then runs it the ordinary way)."""
        self.last_error = None
        lines = live["lines"]
        while True:  # startup events and anything left from an abandoned turn
            try:
                if lines.get_nowait() is None:
                    return self._live_died(live)
            except queue.Empty:
                break
        try:
            with self._turn_lock:
                self._write(live, prompt)
                self._turn = {"live": live, "pending": []}
        except (OSError, ValueError):
            return self._live_died(live)
        try:
            return self._read_turn(live, context, on_text)
        finally:
            with self._turn_lock:
                self._turn = None

    def _read_turn(self, live, context, on_text) -> Optional[str]:
        lines = live["lines"]
        logger.info(f"[{self.name}] Asked through the kept process (cwd={live['cwd']})")
        handle = self._stream_handler(on_text) if on_text else None
        # The limit counts quiet time, not the whole turn: work that keeps
        # reporting is never cut off, and while a tool runs (a build, a test, a
        # subagent) it may be quiet for TOOL_QUIET_SECONDS
        open_tools = set()
        answered = []   # replies given before the last, when words were added as it finished
        last_heard = time.monotonic()
        while True:
            cancelled = context and context.cancelled.is_set()
            quiet = max(self.timeout, TOOL_QUIET_SECONDS) if open_tools else self.timeout
            if cancelled or time.monotonic() - last_heard >= quiet:
                # The only sure way to stop a turn; the next one resumes the session
                self.close()
                self._start_live_soon()
                if cancelled:
                    return ""
                logger.error(f"[{self.name}] Nothing heard from it for {quiet}s")
                self.last_error = f"no output for {quiet} seconds"
                return json.dumps({"result": f"Sorry, {self.name} took too long to respond."})
            try:
                line = lines.get(timeout=0.1)
            except queue.Empty:
                continue
            if line is None:
                return self._live_died(live)
            last_heard = time.monotonic()
            echoed = self._echoed(line)
            if echoed is not None:
                with self._turn_lock:
                    if self._turn and echoed in self._turn["pending"]:
                        self._turn["pending"].remove(echoed)
            self._track_tools(line, open_tools)
            self._note_work(line, context)
            if self.step_sink:
                try:
                    self._report_steps(line)
                except Exception as err:   # the terminal panel never costs a turn
                    logger.warning(f"[{self.name}] A step could not be shown: {err}")
            if handle:
                try:
                    handle(line)
                except Exception as err:
                    logger.error(f"[{self.name}] Stream handler error: {err}")
            if '"result"' in line:
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if event.get("type") == "result":
                    with self._turn_lock:
                        unanswered = bool(self._turn and self._turn["pending"])
                        if not unanswered:
                            self._turn = None   # from here on, more words wait their turn
                    if unanswered:
                        # Words added as it finished: Claude answers them next, in this turn
                        logger.info(f"[{self.name}] Answering what was added while it finished")
                        answered.append(str(event.get("result") or ""))
                        if on_text:
                            on_text("\n\n")
                        continue
                    if event.get("is_error"):
                        self.last_error = str(event.get("result") or event.get("subtype") or "error")[:200]
                    if answered:
                        event["result"] = "\n\n".join(answered + [str(event.get("result") or "")])
                        return json.dumps(event)
                    return line

    # How much of a tool's output the terminal panel shows
    STEP_OUTPUT_LINES, STEP_OUTPUT_CHARS = 40, 4000

    @staticmethod
    def _tool_summary(name: str, args: dict) -> str:
        """One line for a tool call, as a terminal would show it."""
        if name == "Bash":
            return f"$ {args.get('command', '')}"
        for key in ("file_path", "notebook_path", "pattern", "url", "query", "description", "path"):
            if args.get(key):
                return f"{name} {args[key]}"
        detail = json.dumps(args, ensure_ascii=False)
        return f"{name} {detail[:200]}" if args else name

    def _report_steps(self, line: str):
        """Turn one stream-json line into terminal steps: each tool call, its
        output, and the text Claude writes. Partial stream events are skipped;
        the complete messages that follow them carry the same content."""
        if not line.startswith("{") or '"stream_event"' in line[:40]:
            return
        try:
            event = json.loads(line)
        except ValueError:
            return
        if not isinstance(event, dict):
            return
        kind = event.get("type")
        sub = "  " if event.get("parent_tool_use_id") else ""   # a subagent's own work, indented
        message = event.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if kind == "assistant" and isinstance(content, list):
            for block in content:
                if block.get("type") == "tool_use":
                    self.step("tool", sub + self._tool_summary(block.get("name", "tool"), block.get("input") or {}))
                elif block.get("type") == "text" and (block.get("text") or "").strip():
                    self.step("text", sub + block["text"].strip())
        elif kind == "user" and isinstance(content, list):
            for block in content:
                if block.get("type") != "tool_result":
                    continue
                out = block.get("content")
                if isinstance(out, list):
                    out = "\n".join(b.get("text", "") for b in out if isinstance(b, dict))
                out = str(out or "").rstrip()
                lines = out.splitlines()
                if len(lines) > self.STEP_OUTPUT_LINES:
                    out = "\n".join(lines[:self.STEP_OUTPUT_LINES]) + f"\n… {len(lines) - self.STEP_OUTPUT_LINES} more lines"
                if len(out) > self.STEP_OUTPUT_CHARS:
                    out = out[:self.STEP_OUTPUT_CHARS] + " …"
                self.step("error" if block.get("is_error") else "output",
                          "\n".join(sub + l for l in (out or "(no output)").splitlines()))

    @staticmethod
    def _track_tools(line: str, open_tools: set):
        """Keep `open_tools` to the ids of tool calls started and not yet answered."""
        if '"tool_use"' not in line and '"tool_result"' not in line:
            return
        try:
            event = json.loads(line)
        except ValueError:
            return
        if not isinstance(event, dict):
            return
        blocks = []
        if event.get("type") == "stream_event":
            blocks = [(event.get("event") or {}).get("content_block") or {}]
        elif event.get("type") in ("assistant", "user"):
            message = event.get("message")
            content = message.get("content") if isinstance(message, dict) else None
            blocks = content if isinstance(content, list) else []
        for block in blocks:
            if block.get("type") == "tool_use" and block.get("id"):
                open_tools.add(block["id"])
            elif block.get("type") == "tool_result":
                open_tools.discard(block.get("tool_use_id"))

    @staticmethod
    def _note_work(line: str, context):
        """Mark the turn once Claude starts using a tool, so the listener
        does not restart it to take in more words (core/turn_context.py)."""
        if context is not None and '"type":"tool_use"' in line:
            acted = getattr(context, "acted", None)
            if acted is not None:
                acted.set()

    def _live_died(self, live) -> Optional[str]:
        """The kept process ended by itself (signed out, session gone, crash)."""
        time.sleep(0.1)
        err = "".join(live["stderr"]).strip()
        logger.warning(f"[{self.name}] Kept process ended (exit {live['proc'].poll()}): {err[:300]}")
        with self._live_lock:
            if self._live is live:
                self._live = None
        self.last_error = err[:200] or "the claude process ended"
        return None

    def _mcp_args(self):
        if self.mcp in (None, "all"):
            return []
        if self.mcp == "none":
            return ["--strict-mcp-config"]
        wanted = [self.mcp] if isinstance(self.mcp, str) else list(self.mcp)
        try:
            known = json.loads((Path.home() / ".claude.json").read_text()).get("mcpServers", {})
        except (OSError, ValueError):
            known = {}
        chosen = {name: known[name] for name in wanted if name in known}
        missing = [name for name in wanted if name not in known]
        if missing:
            logger.warning(f"[{self.name}] MCP servers not found in user config, skipped: {missing}")
        args = ["--strict-mcp-config"]
        if chosen:
            args += ["--mcp-config", json.dumps({"mcpServers": chosen})]
        return args

    @staticmethod
    def _held(raw: str):
        try:
            denials = json.loads(raw).get("permission_denials") or []
        except (ValueError, AttributeError):
            return []
        held = []
        for d in denials:
            tool_input = d.get("tool_input") or {}
            detail = tool_input.get("command") or tool_input.get("file_path") or tool_input.get("notebook_path") or ""
            item = {"tool": d.get("tool_name") or "tool", "detail": str(detail)}
            if item not in held:
                held.append(item)
        return held

    @staticmethod
    def _approved(rule: str, approved) -> bool:
        """An ask rule is lifted for the approved run when it covers an approved command."""
        prefix = rule_prefix(rule)
        return bool(prefix) and any(
            sub.startswith(prefix) for a in approved if a["tool"] == "Bash" for sub in subcommands(a["detail"]))

    @staticmethod
    def _allow_rules(approved):
        rules = []
        for a in approved:
            if a["tool"] == "Bash":
                rules.append(f"Bash({a['detail']})")
            elif a["detail"]:
                rules.append(f"{a['tool']}({a['detail']})")
            else:
                rules.append(a["tool"])
        return rules

    def reset_session(self):
        super().reset_session()
        self.last_held, self.approve_next = [], []
        if self._warm:
            self.close()
            self._start_live_soon()

    def set_state(self, state):
        before = self.session_id
        super().set_state(state)
        if self._warm and self.session_id != before:
            self.close()
            self._start_live_soon()

    # Replies can be spoken while they are being written (execute(on_text=...))
    streams = True
    # The spoken-reply hint rides as --append-system-prompt, not in each question
    spoken_system = True

    @staticmethod
    def _stream_handler(on_text):
        """Turns stream-json lines into on_text(piece) calls for the main
        conversation's text; on_text(None) once a tool was refused for lack of
        permission, since what follows explains the refusal and the cockpit asks
        its own question instead."""
        wrote = [False]   # whether any text came yet, so the next block starts a new paragraph

        def handle(line):
            try:
                event = json.loads(line)
            except ValueError:
                return
            if event.get("parent_tool_use_id"):
                return  # a subagent's own text
            if event.get("type") == "stream_event":
                inner = event.get("event") or {}
                delta = inner.get("delta") or {}
                if inner.get("type") == "content_block_start" and wrote[0] \
                        and (inner.get("content_block") or {}).get("type") == "text":
                    on_text("\n\n")   # text written after a tool call is a new paragraph
                if inner.get("type") == "content_block_delta" and delta.get("type") == "text_delta":
                    wrote[0] = True
                    on_text(delta.get("text") or "")
            elif event.get("type") == "user":
                for block in ((event.get("message") or {}).get("content") or []):
                    if isinstance(block, dict) and block.get("type") == "tool_result" and block.get("is_error"):
                        body = json.dumps(block.get("content", ""))
                        if "permission" in body.lower() or "haven't granted" in body.lower():
                            on_text(None)
        return handle

    @staticmethod
    def _result_line(raw: str) -> str:
        """The final {"type": "result", ...} event of a stream-json run."""
        for line in reversed((raw or "").splitlines()):
            line = line.strip()
            if line.startswith("{"):
                try:
                    if json.loads(line).get("type") == "result":
                        return line
                except ValueError:
                    continue
        return raw

    def _turn_flags(self, approved) -> list:
        """Everything on the command line but the prompt and the output format."""
        flags = []
        if self.model:
            flags += ["--model", self.model]
        if self.effort:
            flags += ["--effort", str(self.effort)]
        if self.readonly:
            flags += ["--permission-mode", "plan"]
        else:
            # Before 2026-11-10 "full" passed no mode, and `claude -p` without one
            # refuses every edit and command (Manual mode), so voice turns were
            # read-only in practice
            flags += ["--permission-mode", "auto"]
            asks = [r for r in self.confirm_first if not self._approved(r, approved)]
            if asks:
                flags += ["--settings", json.dumps({"permissions": {"ask": asks}})]
            if approved:
                flags += ["--allowedTools", *self._allow_rules(approved)]
        if self.session_id:
            flags += ["--resume", self.session_id]
        flags += ["--append-system-prompt",
                  SPOKEN_SYSTEM.format(name=self.name) + (f" Your role on this team: {self.role}" if self.role else "")]
        return flags + self._mcp_args()

    def execute(self, prompt: str, cwd: Optional[str] = None, context=None, on_text=None) -> str:
        self.last_held = []
        if not prompt or not prompt.strip():
            return "Yes, how can I help you?"
        approved, self.approve_next = self.approve_next, []

        raw = None
        if self._warm and not approved:
            if context and context.cancelled.is_set():
                return ""
            live = self._live_process(cwd)
            if live is not None:
                raw = self._execute_live(live, prompt, context=context, on_text=on_text)
                if raw is None and self.session_id is None and not (context and context.cancelled.is_set()):
                    # Nothing to lose by trying once more with a new process
                    live = self._live_process(cwd)
                    raw = self._execute_live(live, prompt, context=context, on_text=on_text) if live else None
                if raw is None and self.last_error:
                    return f"Error running {self.name}: {self.last_error[:150]}"
        if raw is None:
            # A fresh process for this turn. An approved re-run needs its own
            # command line (the approved commands are allowed for this turn only),
            # and two processes must not write to one session at once.
            if self._warm:
                self.close()
            # The prompt goes first: --mcp-config takes several values and would
            # swallow a prompt placed after it
            cmd = [self.cli_binary, "-p", prompt]
            cmd += (["--output-format", "stream-json", "--verbose", "--include-partial-messages"]
                    if on_text else ["--output-format", "json"])
            cmd += self._turn_flags(approved)
            try:
                if on_text:
                    handle = self._stream_handler(on_text)
                    raw = self._result_line(self.run_streaming(
                        cmd, lambda line: (self._note_work(line, context), handle(line)), cwd=cwd, context=context))
                else:
                    raw = self.run_subprocess(cmd, cwd=cwd, context=context)
            finally:
                if self._warm:
                    text, session = self.parse_json_reply(raw or "", ("result",), ("session_id",))
                    self.session_id = session or self.session_id
                    self._start_live_soon()
        self.last_held = self._held(raw)
        text, session = self.parse_json_reply(raw, ("result",), ("session_id",))
        if session and session != self.session_id:
            self.session_id = session
        return text or f"{self.name} did not answer."
