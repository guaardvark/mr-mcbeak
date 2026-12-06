// The conversation as it happens: who was called, who is thinking, the reply as it is
// written and the sentence being spoken. Everything shown comes from the listener's
// live feed (GET /api/mcbeak/live); nothing here is animated on a guess.
import React, { useEffect, useMemo, useRef, useState } from "react";
import { Alert, Box, Button, Chip, Paper, Tooltip, Typography } from "@mui/material";
import StopIcon from "@mui/icons-material/Stop";
import { alpha, keyframes } from "@mui/material/styles";
import MicIcon from "@mui/icons-material/Mic";
import MicOffIcon from "@mui/icons-material/MicOff";
import { BASE_URL } from "@/api/apiClient";

const POLL_MS = 250;
const IDLE_POLL_MS = 2000;
const KEEP_EVENTS = 200;
const KEEP_STEPS = 1500;
// One colour per member, by place on the team, so a voice keeps its colour all session.
export const COLOURS = ["#6ea8fe", "#ff9f6b", "#4fd1a1", "#e58bd8", "#f2c94c", "#5fd0e6", "#ff7a8a", "#a78bfa"];
// A frame this loud fills the meter; speech at the desk microphone measured about 0.1.
const FULL_LEVEL = 0.12;

const spin = keyframes({ to: { transform: "rotate(360deg)" } });
const bounce = keyframes({ "0%, 100%": { transform: "scaleY(0.25)" }, "50%": { transform: "scaleY(1)" } });
const blink = keyframes({ "0%, 49%": { opacity: 1 }, "50%, 100%": { opacity: 0 } });
const rise = keyframes({ from: { opacity: 0, transform: "translateY(6px)" }, to: { opacity: 1, transform: "none" } });
const calm = { "@media (prefers-reduced-motion: reduce)": { animation: "none" } };

/**
 * Follows the live feed. Returns the latest document, the events so far and why it is missing, if it is.
 *
 * The feed comes over one held event stream. A browser keeps only a few connections to a site, and
 * asking several times a second queued behind the app's other requests, seconds behind the voice.
 * A server without the stream is polled instead.
 */
export const useLive = ({ steps: withSteps = false } = {}) => {
  const [doc, setDoc] = useState(null);
  const [events, setEvents] = useState([]);
  // "step" events (each command, its output, the text written) are the terminal
  // panel's, kept apart so they do not push the conversation out of KEEP_EVENTS
  const [steps, setSteps] = useState([]);
  const [problem, setProblem] = useState(null);
  const cursor = useRef({ started: null, seq: 0 });

  useEffect(() => {
    let stopped = false;
    let timer = null;
    let stream = null;

    // Takes one feed document; true when the listener is up and saying what it is doing.
    // `partial` when it was asked for from an event number that may belong to an earlier listener.
    const take = (live, partial = false) => {
      if (!live.running) {
        setProblem(null);
        setDoc(null);
        return false;
      }
      if (live.live === false) {
        setProblem("old-listener");
        return false;
      }
      setProblem(null);
      let fresh = live.events || [];
      if (cursor.current.started !== live.started) {
        // A restarted listener numbers its events from one again.
        cursor.current = { started: live.started, seq: 0 };
        setEvents([]);
        setSteps([]);
        if (partial) fresh = [];   // the next request starts from its beginning
      }
      fresh = fresh.filter((e) => e.seq > cursor.current.seq);
      if (fresh.length) {
        cursor.current.seq = fresh[fresh.length - 1].seq;
        const said = fresh.filter((e) => e.type !== "step");
        if (said.length) setEvents((have) => [...have, ...said].slice(-KEEP_EVENTS));
        if (withSteps) {
          const done = fresh.filter((e) => e.type === "step");
          if (done.length) setSteps((have) => [...have, ...done].slice(-KEEP_STEPS));
        }
      }
      setDoc(live);
      return true;
    };

    const poll = async () => {
      let next = IDLE_POLL_MS;
      if (!document.hidden) {
        try {
          const asked = cursor.current.seq;
          const reply = await fetch(`${BASE_URL}/mcbeak/live?since=${asked}`);
          if (stopped) return;
          if (reply.status === 404) setProblem("old-server");
          else if (reply.status === 403) setProblem("not-here");
          else if (reply.ok) {
            const body = await reply.json();
            if (take(body.data || body, asked > 0)) next = POLL_MS;
          }
        } catch {
          if (stopped) return;
          setDoc(null);
        }
      }
      if (!stopped) timer = setTimeout(poll, next);
    };

    const follow = (failures = 0) => {
      const { seq, started } = cursor.current;
      let heard = false;
      stream = new EventSource(`${BASE_URL}/mcbeak/live/stream?since=${seq}${started ? `&started=${started}` : ""}`);
      stream.onmessage = (message) => {
        heard = true;
        try { take(JSON.parse(message.data)); } catch { /* a cut-off line; the next one is whole */ }
      };
      stream.onerror = () => {
        // Reopened by hand, so the address carries the place the page has reached.
        stream.close();
        if (stopped) return;
        if (!heard && failures >= 1) poll();
        else timer = setTimeout(() => follow(heard ? 0 : failures + 1), 1000);
      };
    };

    if (typeof EventSource === "undefined") poll();
    else follow();
    return () => {
      stopped = true;
      clearTimeout(timer);
      if (stream) stream.close();
    };
  }, []);

  return { doc, events, steps, problem };
};

const initials = (name) => (name || "?").split(/\s+/).map((w) => w[0]).join("").slice(0, 2).toUpperCase();
const seconds = (n) => (n == null ? "" : `${n < 10 ? n.toFixed(1) : Math.round(n)} s`);

const Bars = ({ colour, count = 5, height = 18 }) => (
  <Box sx={{ display: "flex", alignItems: "center", gap: "3px", height }} aria-hidden>
    {Array.from({ length: count }, (_, i) => (
      <Box
        key={i}
        sx={{
          width: 3, height: "100%", borderRadius: 2, bgcolor: colour, transformOrigin: "center",
          animation: `${bounce} ${0.7 + (i % 3) * 0.18}s ease-in-out ${i * 0.09}s infinite`, ...calm,
        }}
      />
    ))}
  </Box>
);

/** The microphone's own level, frame by frame, as the listener measured it. */
const MicMeter = ({ microphone, running }) => {
  const levels = (microphone && microphone.levels) || [];
  const open = Boolean(running && microphone && microphone.open);
  const hearing = Boolean(open && microphone.hearing);
  return (
    <Box
      sx={(theme) => ({
        display: "flex", alignItems: "center", gap: 1.5, px: 2, py: 1.25, borderRadius: 999, minWidth: 220,
        border: `1px solid ${hearing ? theme.palette.success.main : theme.palette.divider}`,
        bgcolor: hearing ? alpha(theme.palette.success.main, 0.1) : "transparent", transition: "all 200ms",
      })}
    >
      {open ? <MicIcon color={hearing ? "success" : "action"} /> : <MicOffIcon color="disabled" />}
      <Box sx={{ display: "flex", alignItems: "center", gap: "2px", height: 28, flex: 1 }} aria-hidden>
        {Array.from({ length: 24 }, (_, i) => {
          const level = open ? levels[levels.length - 24 + i] || 0 : 0;
          return (
            <Box
              key={i}
              sx={(theme) => ({
                flex: 1, borderRadius: 1, minHeight: 2, transition: "height 120ms linear",
                height: `${Math.max(6, Math.min(100, (level / FULL_LEVEL) * 100))}%`,
                bgcolor: hearing ? theme.palette.success.main : theme.palette.text.disabled,
              })}
            />
          );
        })}
      </Box>
    </Box>
  );
};

const headline = (doc, running) => {
  if (!running) return { title: "Not listening", detail: "Start listening to open this machine's microphone." };
  if (!doc) return { title: "Starting", detail: "Loading the speech models." };
  if (doc.microphone.paused) return { title: "Microphone off", detail: "Mr. McBeak is still running and work under way carries on. Start listening to open the microphone." };
  if (!doc.microphone.open) return { title: "Starting", detail: "The microphone is not open yet." };
  const speaking = doc.members.filter((m) => m.state === "speaking");
  const thinking = doc.members.filter((m) => m.state === "thinking");
  if (speaking.length) return { title: `${speaking[0].name} is speaking`, detail: "Talk over the reply to quiet it." };
  if (thinking.length) {
    const names = thinking.map((m) => m.name);
    return {
      title: names.length === 1 ? `${names[0]} is thinking` : `${names.length} are thinking`,
      detail: names.length > 1 ? names.join(", ") : "",
    };
  }
  if (doc.microphone.hearing) return { title: "Hearing you", detail: "" };
  if (doc.attention) {
    const left = doc.attention.seconds_left;
    return {
      title: `${doc.attention.name} is listening`,
      detail: left == null ? "" : `Keep talking without a name for ${Math.ceil(left)} s.`,
    };
  }
  return { title: "Waiting for a name", detail: 'Say "Hey team", or "Hey" and a name.' };
};

/**
 * The job the team is working on together, read from the feed's "job" events: who leads, each
 * part with its member, role and state, and the result. Null when the last thing asked was not a job.
 */
const jobFrom = (events) => {
  let job = null;
  events.forEach((e) => {
    if (e.type === "ask" && job && e.turn !== job.turn) job = null;
    if (e.type === "interrupted" && job && !job.done) job = null;
    if (e.type !== "job") return;
    if (e.stage === "started") {
      job = { turn: e.turn, lead: e.lead, leadName: e.lead_name, text: e.job, folder: e.folder, parts: [], notes: [], done: false };
      return;
    }
    if (!job || job.turn !== e.turn) return;
    job.lead = e.lead || job.lead;
    job.leadName = e.lead_name || job.leadName;
    const part = (state) => job.parts.find((p) => p.member === e.member && p.state === state && (!e.task || p.task === e.task));
    if (e.stage === "plan") {
      job.leadDoing = "";
      (e.plan || []).forEach((p, i) => job.parts.push({ ...p, id: `${e.seq}-${i}`, again: Boolean(e.again), state: "waiting" }));
    } else if (e.stage === "working") {
      if (e.role === "lead" && !part("waiting")) job.leadDoing = e.task;
      else if (part("waiting")) part("waiting").state = "working";
    } else if (e.stage === "handed_in") {
      if (part("working")) part("working").state = "done";
    } else if (e.stage === "failed") {
      const failed = part("working");
      if (failed) Object.assign(failed, { state: e.reason === SKIPPED ? "skipped" : "failed", reason: e.reason });
    } else if (e.stage === "note") {
      job.notes.push(e.text);
    } else if (e.stage === "finished") {
      Object.assign(job, { done: true, leadDoing: "" });
    }
  });
  return job;
};

// The reason the listener gives for a part the user would not wait for.
const SKIPPED = "skipped by the user";
const PART_STATES = { waiting: "Waiting", working: "Working", done: "Handed in", failed: "Could not", skipped: "Skipped" };

/** The plan of a job: one row per part, in the order of the steps. */
const JobPanel = ({ job, colourOf }) => {
  const doing = job.done ? "Finished" : job.leadDoing ? `${job.leadName} is ${job.leadDoing === "planning" ? "planning" : job.leadDoing}` : "";
  return (
    <Box sx={(theme) => ({ mx: 2, mt: 2, p: 1.5, borderRadius: 2, border: `1px solid ${theme.palette.divider}` })}>
      <Box sx={{ display: "flex", alignItems: "baseline", flexWrap: "wrap", gap: 1, mb: job.parts.length ? 1 : 0 }}>
        <Typography variant="subtitle2">Working together</Typography>
        <Typography variant="caption" sx={{ color: colourOf(job.lead) || "text.secondary", fontWeight: 700 }}>
          {job.leadName} leads
        </Typography>
        {doing && <Typography variant="caption" sx={{ color: "text.secondary" }}>{doing}</Typography>}
        {job.done && job.folder && (
          <Typography variant="caption" sx={{ color: "text.secondary", overflowWrap: "anywhere" }}>Board: {job.folder}</Typography>
        )}
      </Box>
      {job.parts.map((p) => {
        const colour = colourOf(p.member);
        return (
          <Box key={p.id} sx={{ display: "flex", alignItems: "baseline", gap: 1, py: 0.25, opacity: p.state === "waiting" ? 0.6 : 1 }}>
            <Typography variant="caption" sx={{ width: 16, color: "text.secondary", flexShrink: 0 }}>{p.step}</Typography>
            <Typography variant="body2" sx={{ fontWeight: 700, color: colour, flexShrink: 0 }}>{p.name}</Typography>
            <Typography variant="body2" sx={{ color: "text.secondary", flex: 1, minWidth: 0, overflowWrap: "anywhere" }}>
              {p.role ? `${p.role}: ` : ""}{p.task}
            </Typography>
            <Tooltip title={p.state === "failed" ? p.reason || "" : ""}>
              <Chip
                size="small" variant={p.state === "working" ? "filled" : "outlined"} label={p.again ? `${PART_STATES[p.state]} (again)` : PART_STATES[p.state]}
                color={p.state === "done" ? "success" : p.state === "failed" ? "warning" : "default"}
                sx={p.state === "working" ? { bgcolor: alpha(colour || "#888", 0.25) } : undefined}
              />
            </Tooltip>
          </Box>
        );
      })}
      {job.notes.map((note, i) => (
        <Typography key={i} variant="caption" sx={{ display: "block", color: "text.secondary", pt: 0.5 }}>
          You added: {note}
        </Typography>
      ))}
    </Box>
  );
};

const stateLabel = (member, now, onJob) => {
  if (member.sitting_out) return "Sitting out";
  const since = member.since && now ? Math.max(0, now - member.since) : null;
  if (member.state === "thinking") return `${onJob ? "Working" : "Thinking"} ${seconds(since)}`.trim();
  if (member.state === "ready") return "Has an answer";
  if (member.state === "speaking") return "Speaking";
  return "";
};

const MemberCard = ({ member, colour, now, called, role, onCall }) => {
  const active = member.state !== "idle";
  const card = (
    <Box
      role={onCall ? "button" : undefined}
      tabIndex={onCall ? 0 : undefined}
      aria-label={onCall ? `${called ? "Stop" : "Start"} talking to ${member.name}` : undefined}
      onClick={onCall}
      onKeyDown={onCall ? (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); onCall(); } } : undefined}
      sx={(theme) => ({
        cursor: onCall ? "pointer" : "default",
        "&:hover": onCall ? { borderColor: alpha(colour, 0.9) } : {},
        display: "flex", flexDirection: "column", alignItems: "center", gap: 0.75, p: 1.5, width: 132,
        borderRadius: 3, border: `1px solid ${active || called ? alpha(colour, 0.7) : theme.palette.divider}`,
        bgcolor: active ? alpha(colour, 0.1) : "transparent", opacity: member.sitting_out ? 0.45 : 1,
        transition: "all 250ms",
      })}
    >
      <Box sx={{ position: "relative", width: 64, height: 64 }}>
        {member.state === "thinking" && (
          <Box
            sx={{
              position: "absolute", inset: -4, borderRadius: "50%",
              background: `conic-gradient(${colour}, ${alpha(colour, 0)} 70%)`,
              animation: `${spin} 1.1s linear infinite`, ...calm,
            }}
          />
        )}
        <Box
          sx={(theme) => ({
            position: "absolute", inset: 0, borderRadius: "50%", display: "flex", alignItems: "center",
            justifyContent: "center", fontWeight: 700, fontSize: 20, color: colour,
            bgcolor: theme.palette.background.paper, border: `2px solid ${colour}`,
            boxShadow: member.state === "speaking" || member.state === "ready" ? `0 0 18px ${alpha(colour, 0.7)}` : "none",
          })}
        >
          {member.state === "speaking" ? <Bars colour={colour} /> : initials(member.name)}
        </Box>
      </Box>
      <Typography variant="subtitle2" noWrap sx={{ maxWidth: "100%" }}>{member.name}</Typography>
      <Typography variant="caption" sx={{ color: active ? colour : "text.secondary", minHeight: 18 }}>
        {stateLabel(member, now, Boolean(role)) || role || (called ? "Listening" : member.kind)}
      </Typography>
    </Box>
  );
  const tip = member.sitting_out ? `Sitting out: ${member.sitting_out}`
    : onCall ? (called ? "Listening for you. Click again to stop." : `Click, then speak to ${member.name}; no name needed.`) : "";
  return tip ? <Tooltip title={tip}>{card}</Tooltip> : card;
};

// In a team reply the voice opens with the speaker's name ("Grok here.", "This is Grok."); the
// caption's label already names the speaker, so the opening is not shown again.
const withoutLeadIn = (name, sentence) => {
  const escaped = name.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  return sentence.replace(new RegExp(`^(?:this is ${escaped}|${escaped}(?: here| speaking)?)\\.\\s*`, "i"), "");
};

/** The sentence being spoken now, large, in the speaker's colour. */
const Caption = ({ member, colour }) => (
  <Box sx={{ minHeight: 96, display: "flex", flexDirection: "column", justifyContent: "center", textAlign: "center", px: 2 }}>
    {member && member.saying && withoutLeadIn(member.name, member.saying) ? (
      <Box key={`${member.key}-${member.saying}`} sx={{ animation: `${rise} 220ms ease-out`, ...calm }}>
        <Typography variant="overline" sx={{ color: colour, letterSpacing: 2 }}>{member.name}</Typography>
        <Typography sx={{ fontSize: { xs: 20, md: 26 }, fontWeight: 600, lineHeight: 1.3 }}>
          {withoutLeadIn(member.name, member.saying)}
        </Typography>
      </Box>
    ) : null}
  </Box>
);

const Note = ({ children }) => (
  <Typography variant="caption" sx={{ alignSelf: "center", color: "text.secondary", py: 0.25 }}>{children}</Typography>
);

const Bubble = ({ name, colour, side = "left", meta, children, live }) => (
  <Box
    sx={(theme) => ({
      alignSelf: side === "right" ? "flex-end" : "flex-start", maxWidth: "min(720px, 86%)", px: 1.75, py: 1,
      borderRadius: 2.5, animation: `${rise} 200ms ease-out`, ...calm,
      bgcolor: side === "right" ? alpha(theme.palette.primary.main, 0.14) : alpha(colour || theme.palette.text.primary, 0.08),
      borderLeft: side === "right" ? "none" : `3px solid ${colour || theme.palette.divider}`,
      outline: live ? `1px dashed ${alpha(colour || theme.palette.text.primary, 0.5)}` : "none",
    })}
  >
    <Box sx={{ display: "flex", alignItems: "baseline", gap: 1, mb: 0.25 }}>
      <Typography variant="caption" sx={{ fontWeight: 700, color: colour || "primary.main" }}>{name}</Typography>
      {meta && <Typography variant="caption" sx={{ color: "text.secondary" }}>{meta}</Typography>}
    </Box>
    <Typography variant="body1" sx={{ whiteSpace: "pre-wrap", overflowWrap: "anywhere" }}>{children}</Typography>
  </Box>
);

const Caret = ({ colour }) => (
  <Box
    component="span"
    sx={{
      display: "inline-block", width: 8, height: "1em", ml: 0.5, verticalAlign: "text-bottom", bgcolor: colour,
      animation: `${blink} 1s step-end infinite`, ...calm,
    }}
  />
);

const Transcript = ({ events, doc, colourOf }) => {
  const box = useRef(null);
  const pinned = useRef(true);
  const answered = useMemo(() => {
    const set = new Set();
    events.forEach((e) => { if (e.type === "reply" && e.turn) set.add(`${e.turn}/${e.member}`); });
    return set;
  }, [events]);
  // Members whose reply has text and is not yet in the history below; the cards show who is still thinking.
  const writing = doc
    ? doc.members.filter((m) => m.state !== "idle" && m.text && !answered.has(`${doc.turn}/${m.key}`))
    : [];
  const liveText = writing.map((m) => m.text.length).join(",");

  useEffect(() => {
    const el = box.current;
    if (el && pinned.current) el.scrollTop = el.scrollHeight;
  }, [events.length, liveText, writing.length]);

  const onScroll = () => {
    const el = box.current;
    pinned.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
  };

  return (
    <Box
      ref={box} onScroll={onScroll}
      sx={{ display: "flex", flexDirection: "column", gap: 1, overflowY: "auto", height: { xs: 320, md: "42vh" }, minHeight: 260, p: 2 }}
    >
      {events.length === 0 && writing.length === 0 && (
        <Note>Nothing said yet. What you ask the team and what each member answers shows here.</Note>
      )}
      {events.map((e) => {
        if (e.type === "ask") {
          return (
            <Bubble key={e.seq} side="right" name={`You to ${e.name}`} meta={e.how}>{e.text}</Bubble>
          );
        }
        if (e.type === "reply") {
          return (
            <Bubble key={e.seq} name={e.name} colour={colourOf(e.member)} meta={e.seconds != null ? `answered in ${seconds(e.seconds)}` : ""}>
              {e.text}
            </Bubble>
          );
        }
        if (e.type === "wake") return <Note key={e.seq}>{e.name} heard its name and is listening</Note>;
        if (e.type === "unaddressed") {
          return <Note key={e.seq}>Heard {e.words} {e.words === 1 ? "word" : "words"} with no name; not passed on</Note>;
        }
        if (e.type === "control") return <Note key={e.seq}>You said "{e.text}"</Note>;
        if (e.type === "interrupted") return <Note key={e.seq}>Interrupted</Note>;
        if (e.type === "stopped") return <Note key={e.seq}>Stopped by {e.how}; anything said while it worked is asked next</Note>;
        if (e.type === "job") {
          if (e.stage === "started") return <Note key={e.seq}>The team is working on this together. {e.lead_name} leads.</Note>;
          if (e.stage === "handed_in") {
            return (
              <Bubble key={e.seq} name={e.name} colour={colourOf(e.member)} meta={`handed in${e.role ? ` as ${e.role}` : ""}`}>
                {e.work}
              </Bubble>
            );
          }
          if (e.stage === "failed") {
            return (
              <Note key={e.seq}>
                {e.reason === SKIPPED ? `You skipped ${e.name}'s part` : `${e.name} could not do its part: ${e.reason}`}
              </Note>
            );
          }
          if (e.stage === "note") return <Note key={e.seq}>Added to the job: {e.text}</Note>;
          if (e.stage === "finished") {
            return (
              <Bubble key={e.seq} name="Result" colour={colourOf(e.lead)} meta={`from ${e.lead_name}`}>
                {e.result}
              </Bubble>
            );
          }
        }
        return null;
      })}
      {writing.map((m) => {
        const colour = colourOf(m.key);
        const waiting = m.state === "ready" ? "waiting to speak" : m.state === "speaking" ? "speaking" : "writing";
        return (
          <Bubble key={`live-${m.key}`} name={m.name} colour={colour} meta={waiting} live>
            {m.text}
            {m.state === "thinking" && <Caret colour={colour} />}
          </Bubble>
        );
      })}
    </Box>
  );
};

const PROBLEMS = {
  "old-server": "Guaardvark has not loaded the live view yet. Restart Guaardvark, then open this page again.",
  "old-listener": "The listener that is running predates the live view. Stop listening and start it again.",
  "not-here": "The live conversation shows on the machine itself. Open this page in a browser on that machine.",
};

/** The questions waiting behind the turn under way, oldest first. */
const Waiting = ({ queue }) => (
  <Box sx={{ px: 2, pb: 1 }}>
    <Typography variant="caption" sx={{ color: "text.secondary" }}>
      Waiting their turn. Nothing you say stops the work under way; it is asked next.
    </Typography>
    {queue.map((q, i) => (
      <Typography key={q.turn} variant="body2" sx={{ color: "text.secondary", animation: `${rise} 0.25s ease-out`, ...calm }}>
        {i + 1}. To {q.name}: {q.text}
      </Typography>
    ))}
  </Box>
);

const LiveStage = ({ running, busy, canSwitch, onSwitch, version, switchError }) => {
  const { doc, events, problem } = useLive();
  const live = running ? doc : null;
  const queue = (live && live.queue) || [];
  const working = Boolean(live) && (queue.length > 0 || live.members.some((m) => m.state !== "idle"));
  const [stopError, setStopError] = useState(null);
  const [micBusy, setMicBusy] = useState(false);
  const micOpen = Boolean(live && live.microphone.open);
  const micPaused = Boolean(live && live.microphone.paused);

  // A click on a member's card does what calling it by name does: it listens for the next words
  const callMember = async (key) => {
    try {
      const reply = await fetch(`${BASE_URL}/mcbeak/attention`, {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ target: key }),
      });
      const body = await reply.json().catch(() => ({}));
      setStopError(reply.ok ? null : body.error || body.message || "That member could not be called from here.");
    } catch {
      setStopError("Guaardvark did not answer.");
    }
  };

  // Stop listening closes the microphone only; the listener, its assistants and their work carry on
  const setMic = async (on) => {
    setMicBusy(true);
    try {
      const reply = await fetch(`${BASE_URL}/mcbeak/listening`, {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ on }),
      });
      const body = await reply.json().catch(() => ({}));
      setStopError(reply.ok ? null : body.error || body.message || "The microphone could not be switched from here.");
    } catch {
      setStopError("Guaardvark did not answer.");
    } finally {
      setMicBusy(false);
    }
  };

  const stopWork = async () => {
    try {
      const reply = await fetch(`${BASE_URL}/mcbeak/interrupt`, { method: "POST" });
      const body = await reply.json().catch(() => ({}));
      setStopError(reply.ok ? null : body.error || body.message || "The work could not be stopped from here.");
    } catch {
      setStopError("Guaardvark did not answer.");
    }
  };

  // Escape stops the work, as it does in the listener's own terminal. A key
  // pressed in a text field, a menu or a dialog belongs to that control.
  useEffect(() => {
    if (!working) return undefined;
    const onKey = (e) => {
      if (e.key !== "Escape" || e.defaultPrevented) return;
      if (e.target instanceof Element && e.target.closest("input, textarea, select, [role='listbox'], [role='menu'], [role='dialog']")) return;
      stopWork();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [working]);
  const colours = useMemo(() => {
    const map = {};
    ((doc && doc.members) || []).forEach((m, i) => { map[m.key] = COLOURS[i % COLOURS.length]; });
    return map;
  }, [doc]);
  const colourOf = (key) => colours[key];
  const head = headline(live, running);
  const speaker = live ? live.members.find((m) => m.state === "speaking" && m.saying) : null;
  const target = live && live.attention ? live.attention.target : null;
  const called = (key) => Boolean(target) && (target === key || target === "team");
  const job = useMemo(() => (live ? jobFrom(events) : null), [events, live]);
  // What a member is on the job: the lead, or the role of the part it has now (else its latest part).
  const roleOf = (key) => {
    if (!job) return "";
    const parts = job.parts.filter((p) => p.member === key);
    const part = parts.find((p) => p.state === "working") || parts[parts.length - 1];
    return (part && part.role) || (key === job.lead ? "lead" : "");
  };

  return (
    <Paper
      variant="outlined"
      sx={(theme) => ({
        overflow: "hidden", borderRadius: 3,
        background: `radial-gradient(1200px 320px at 50% -80px, ${alpha(theme.palette.primary.main, 0.16)}, transparent 70%)`,
      })}
    >
      <Box sx={{ display: "flex", alignItems: "center", flexWrap: "wrap", gap: 2, p: 2 }}>
        <MicMeter microphone={live && live.microphone} running={running} />
        <Box sx={{ flex: 1, minWidth: 200 }}>
          <Typography variant="h6" sx={{ lineHeight: 1.2 }}>{head.title}</Typography>
          <Typography variant="body2" sx={{ color: "text.secondary", minHeight: 20 }}>{head.detail}</Typography>
        </Box>
        {running && version && <Chip size="small" variant="outlined" label={`Mr. McBeak ${version}`} />}
        {working && (
          <Tooltip describeChild title="Stops whoever is working; what you said meanwhile is asked next. Esc does the same.">
            <Button variant="contained" color="error" startIcon={<StopIcon />} onClick={stopWork}>Stop work</Button>
          </Tooltip>
        )}
        {!running && (
          <Button variant="contained" disabled={busy || !canSwitch} onClick={() => onSwitch(true)}>Start listening</Button>
        )}
        {running && (micOpen || !micPaused) && (
          <Tooltip describeChild title="Closes the microphone. Mr. McBeak keeps running and work under way carries on.">
            <span>
              <Button variant="outlined" disabled={micBusy || !micOpen} onClick={() => setMic(false)}>Stop listening</Button>
            </span>
          </Tooltip>
        )}
        {running && micPaused && !micOpen && (
          <Button variant="contained" disabled={micBusy} onClick={() => setMic(true)}>Start listening</Button>
        )}
        {running && (
          <Tooltip describeChild title="Turns Mr. McBeak off: the microphone closes and any work its assistants are doing ends.">
            <span>
              <Button size="small" color="inherit" disabled={busy || !canSwitch} onClick={() => onSwitch(false)}>Turn off</Button>
            </span>
          </Tooltip>
        )}
      </Box>
      {switchError && <Alert severity="error" sx={{ mx: 2, mb: 1 }}>{switchError}</Alert>}
      {stopError && <Alert severity="error" sx={{ mx: 2, mb: 1 }} onClose={() => setStopError(null)}>{stopError}</Alert>}
      {running && problem && <Alert severity="info" sx={{ mx: 2, mb: 2 }}>{PROBLEMS[problem]}</Alert>}

      {live && (
        <>
          <Box sx={{ display: "flex", flexWrap: "wrap", justifyContent: "center", gap: 1.5, px: 2, pt: 1 }}>
            {live.members.map((m) => (
              <MemberCard key={m.key} member={m} colour={colourOf(m.key)} now={live.now} called={called(m.key)} role={roleOf(m.key)}
                onCall={() => callMember(m.key)} />
            ))}
          </Box>
          {job && <JobPanel job={job} colourOf={colourOf} />}
          <Caption member={speaker} colour={speaker ? colourOf(speaker.key) : undefined} />
          {queue.length > 0 && <Waiting queue={queue} />}
          <Box sx={{ borderTop: 1, borderColor: "divider" }}>
            <Transcript events={events} doc={live} colourOf={colourOf} />
          </Box>
        </>
      )}
      {!running && (
        <Typography variant="body2" sx={{ color: "text.secondary", px: 2, pb: 2 }}>
          Starting opens this machine's microphone; stopping closes it. A copy started in a terminal without a status
          port shows here as not running.
        </Typography>
      )}
    </Paper>
  );
};

export default LiveStage;
