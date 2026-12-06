// The terminal panel: what each assistant on the voice team is doing, as a terminal would show it
// (each command, its output, the text it writes), on every page of the app while the listener runs.
// It comes from the listener's live feed ("step" events, plus what was asked and each reply for
// assistants that cannot report their steps), so every assistant shows here the same way.
// "Pop out" moves it to a window of its own that stays open whatever page this tab is on.
import React, { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { Box, Fab, IconButton, Paper, Tooltip, Typography } from "@mui/material";
import TerminalIcon from "@mui/icons-material/Terminal";
import OpenInNewIcon from "@mui/icons-material/OpenInNew";
import CloseIcon from "@mui/icons-material/Close";
import { COLOURS, useLive } from "./LiveStage";

const OPEN_KEY = "mcbeak.terminal.open";
const FONT = "ui-monospace, SFMono-Regular, Menlo, Consolas, 'Liberation Mono', monospace";
const KIND_COLOUR = { tool: "#8be9fd", output: "#b8c0cc", error: "#ff7b72", text: "#e6edf3", you: "#f2c94c", note: "#7d8590" };

const colourFor = (member, order) => COLOURS[Math.max(0, order.indexOf(member)) % COLOURS.length];

/** The lines to show: steps, plus what was asked, replies from assistants that reported no steps, and notes. */
const terminalLines = (events, steps) => {
  const stepped = new Set(steps.filter((s) => s.kind === "text").map((s) => `${s.turn}/${s.member}`));
  const lines = [];
  for (const e of [...events, ...steps].sort((a, b) => a.seq - b.seq)) {
    if (e.type === "step") lines.push({ seq: e.seq, member: e.member, name: e.name, kind: e.kind, text: e.text });
    else if (e.type === "ask") lines.push({ seq: e.seq, member: e.target, name: "you", kind: "you", text: `${e.name ? `${e.name}, ` : ""}${e.text}${e.how ? `  (${e.how})` : ""}` });
    else if (e.type === "reply" && e.member && !stepped.has(`${e.turn}/${e.member}`)) lines.push({ seq: e.seq, member: e.member, name: e.name, kind: "text", text: e.text });
    else if (e.type === "stopped") lines.push({ seq: e.seq, kind: "note", text: `stopped by ${e.how}` });
    else if (e.type === "interrupted") lines.push({ seq: e.seq, kind: "note", text: "interrupted" });
  }
  return lines;
};

/** The terminal itself, in inline styles only, so it renders the same in the pop-out window. */
const TerminalView = ({ lines, order, height = "100%" }) => {
  const box = useRef(null);
  const pinned = useRef(true);   // follows new lines until the reader scrolls up
  useLayoutEffect(() => {
    if (box.current && pinned.current) box.current.scrollTop = box.current.scrollHeight;
  }, [lines.length]);
  return (
    <div
      ref={box}
      onScroll={(e) => { const el = e.currentTarget; pinned.current = el.scrollHeight - el.scrollTop - el.clientHeight < 24; }}
      style={{ height, overflowY: "auto", background: "#0d1117", color: "#e6edf3", font: `12.5px/1.45 ${FONT}`, padding: "8px 10px", boxSizing: "border-box" }}
    >
      {lines.length === 0 && <div style={{ color: KIND_COLOUR.note }}>Nothing yet. Ask the team something and its work shows here.</div>}
      {lines.map((l) => (
        <div key={l.seq} style={{ display: "flex", gap: 8, whiteSpace: "pre-wrap", wordBreak: "break-word", marginTop: l.kind === "you" ? 8 : 0 }}>
          <span style={{ flex: "0 0 auto", minWidth: 64, color: l.kind === "you" ? KIND_COLOUR.you : l.member ? colourFor(l.member, order) : KIND_COLOUR.note }}>
            {l.kind === "note" ? "" : l.name}
          </span>
          <span style={{ color: KIND_COLOUR[l.kind] || KIND_COLOUR.text, fontStyle: l.kind === "note" ? "italic" : "normal" }}>{l.text}</span>
        </div>
      ))}
    </div>
  );
};

/** A window of its own for the terminal; closing it brings the panel back to the page. */
const PopOut = ({ onClose, children }) => {
  const [host, setHost] = useState(null);
  useEffect(() => {
    const win = window.open("", "mcbeak-terminal", "width=820,height=560");
    if (!win) { onClose(); return undefined; }   // blocked by the browser
    win.document.title = "Voice team terminal";
    win.document.body.style.cssText = "margin:0;background:#0d1117;height:100vh";
    win.document.body.innerHTML = "";
    const root = win.document.createElement("div");
    root.style.height = "100vh";
    win.document.body.appendChild(root);
    setHost(root);
    const closed = setInterval(() => { if (win.closed) onClose(); }, 500);
    const leave = () => win.close();
    window.addEventListener("beforeunload", leave);
    return () => { clearInterval(closed); window.removeEventListener("beforeunload", leave); if (!win.closed) win.close(); };
  }, []);   // eslint-disable-line react-hooks/exhaustive-deps
  return host ? createPortal(children, host) : null;
};

const TerminalDock = () => {
  const { doc, events, steps } = useLive({ steps: true });
  const [open, setOpen] = useState(() => localStorage.getItem(OPEN_KEY) === "1");
  const [popped, setPopped] = useState(false);
  const lines = useMemo(() => terminalLines(events, steps), [events, steps]);
  const order = useMemo(() => [...new Set(lines.map((l) => l.member).filter(Boolean))], [lines]);
  const working = Object.values(doc?.members || {}).some((m) => m.state && m.state !== "idle");
  useEffect(() => { localStorage.setItem(OPEN_KEY, open ? "1" : "0"); }, [open]);

  if (!doc) return null;   // the listener is not running
  if (popped) {
    return (
      <PopOut onClose={() => setPopped(false)}>
        <TerminalView lines={lines} order={order} />
      </PopOut>
    );
  }
  return (
    <>
      {!open && (
        <Tooltip title="Voice team terminal" placement="left">
          <Fab size="small" onClick={() => setOpen(true)} aria-label="Open the voice team terminal"
            sx={{ position: "fixed", bottom: 44, right: 88, zIndex: 1400, bgcolor: "#0d1117", color: working ? "#4fd1a1" : "#e6edf3", border: "1px solid rgba(255,255,255,0.24)", "&:hover": { bgcolor: "#161b22" } }}>
            <TerminalIcon fontSize="small" />
          </Fab>
        </Tooltip>
      )}
      {open && (
        <Paper elevation={8} sx={{ position: "fixed", bottom: 100, right: 24, zIndex: 1400, width: 600, height: 360, minWidth: 320, minHeight: 160, maxWidth: "calc(100vw - 48px)", maxHeight: "calc(100vh - 140px)", resize: "both", overflow: "hidden", display: "flex", flexDirection: "column", bgcolor: "#0d1117", border: "1px solid rgba(255,255,255,0.16)" }}>
          <Box sx={{ display: "flex", alignItems: "center", px: 1, py: 0.25, borderBottom: "1px solid rgba(255,255,255,0.12)", color: "#e6edf3" }}>
            <TerminalIcon fontSize="small" sx={{ mr: 1, color: working ? "#4fd1a1" : "inherit" }} />
            <Typography variant="caption" sx={{ flexGrow: 1, fontFamily: FONT }}>Voice team terminal{working ? " · working" : ""}</Typography>
            <Tooltip title="Pop out into its own window"><IconButton size="small" sx={{ color: "inherit" }} onClick={() => setPopped(true)}><OpenInNewIcon fontSize="small" /></IconButton></Tooltip>
            <Tooltip title="Close"><IconButton size="small" sx={{ color: "inherit" }} onClick={() => setOpen(false)}><CloseIcon fontSize="small" /></IconButton></Tooltip>
          </Box>
          <Box sx={{ flexGrow: 1, minHeight: 0 }}>
            <TerminalView lines={lines} order={order} />
          </Box>
        </Paper>
      )}
    </>
  );
};

export default TerminalDock;
