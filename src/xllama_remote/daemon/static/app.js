// SPDX-License-Identifier: MIT
// The thin web client of the local daemon (ADR 0001, #46/#47).
//
// Same origin as the API; no framework, no build step. Rules this file keeps:
// - the token lives in sessionStorage of this tab and goes only in the
//   Authorization header: never in a URL, never in localStorage;
// - everything the model or a tool produced is set with textContent, never
//   parsed as HTML; bidi and invisible characters are shown as escapes;
// - events are read with fetch() and a ReadableStream (EventSource cannot send
//   the header), resumed from the last event seen after a drop; each turn's
//   stream belongs to one session and is aborted when the view leaves it;
// - an approval is answered only by a tap on Allow or Deny. Leaving the
//   session declines what is open; closing or reloading the tab leaves it to
//   the daemon, which re-sends it on reconnect and denies it when nobody
//   comes back within its grace (30 s).
"use strict";

const $ = (id) => document.getElementById(id);
const store = window.sessionStorage;
const ENV_TAG = "<environment_context>";
const END = new Set(["done", "error", "cancelled"]);
const PREVIEW = 400; // characters of a tool line shown

const state = {
  token: store.getItem("xlr-token"),
  client: tabClientId(),
  session: null, // the open session's id
  reader: null, // { session, controller } of the turn being read
  pending: new Map(), // approval id -> { card, session, timer }
};

// A duplicated tab copies sessionStorage: give it its own client id, so two
// tabs are never one controller (window.name is not copied).
function tabClientId() {
  let id = store.getItem("xlr-client");
  if (!id || window.name !== "xlr:" + id) {
    const bytes = new Uint8Array(8);
    crypto.getRandomValues(bytes);
    id = "web-" + Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
    store.setItem("xlr-client", id);
    window.name = "xlr:" + id;
  }
  return id;
}

// Right-to-left overrides and invisible characters can make a command read
// differently from what runs ("Trojan Source"): show them, do not apply them.
const HIDDEN = /[​-‏‪-‮⁦-⁩﻿]/g;
function visible(text) {
  return String(text ?? "").replace(
    HIDDEN,
    (c) => "⟨U+" + c.charCodeAt(0).toString(16).toUpperCase().padStart(4, "0") + "⟩",
  );
}

function clip(text, limit = PREVIEW) {
  const value = visible(text);
  return value.length > limit ? value.slice(0, limit) + " …" : value;
}

// -- API --------------------------------------------------------------------

class ApiError extends Error {
  constructor(status, code, message) {
    super(message);
    this.status = status;
    this.code = code;
  }
}

function headers(extra = {}) {
  return {
    Authorization: "Bearer " + state.token,
    "X-Xlr-Client": state.client,
    ...extra,
  };
}

async function failure(reply) {
  let error = {};
  try {
    error = (await reply.json()).error || {};
  } catch (_) {}
  return new ApiError(reply.status, error.code || "", error.message || "HTTP " + reply.status);
}

async function api(method, path, body, options = {}) {
  const init = { method, headers: headers(), cache: "no-store", ...options };
  if (body !== undefined) {
    init.headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(body);
  }
  const reply = await fetch(path, init);
  if (reply.status === 204) return null;
  if (!reply.ok) {
    const error = await failure(reply);
    if (error.status === 401) signedOut();
    throw error;
  }
  return reply.json();
}

function explain(error) {
  if (!(error instanceof ApiError)) return "The daemon cannot be reached.";
  if (error.status === 401) return "The token was refused. Paste it again.";
  if (error.code === "controller_attached") return "This session is in use by another client.";
  if (error.code === "busy") return "The console is busy with another session. Try again shortly.";
  return error.message;
}

// A refused token (rotated, or the daemon restarted with a new one): back to
// the login, with nothing stale kept.
function signedOut() {
  stopReading();
  clearApprovals();
  state.token = null;
  store.removeItem("xlr-token");
  store.removeItem("xlr-open");
  $("login-error").textContent = "The token was refused. Paste it again.";
  show("login");
}

// -- views ------------------------------------------------------------------

function show(view) {
  for (const id of ["login", "sessions", "chat"]) $(id).hidden = id !== view;
  $("back").hidden = view !== "chat";
  $("logout").hidden = view === "login";
}

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text; // text only, never markup
  return node;
}

function scrollDown() {
  window.requestAnimationFrame(() => {
    const main = document.querySelector("main");
    if (main) main.scrollTop = main.scrollHeight; // above the sticky composer
  });
}

// -- login ------------------------------------------------------------------

$("login-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  state.token = $("token").value.trim();
  $("token").value = "";
  try {
    await api("GET", "/health");
    store.setItem("xlr-token", state.token);
    $("login-error").textContent = "";
    await listSessions();
  } catch (error) {
    state.token = null;
    store.removeItem("xlr-token");
    $("login-error").textContent = explain(error);
  }
});

$("logout").addEventListener("click", () => {
  leaveSession("the page forgot its token");
  state.token = null;
  store.removeItem("xlr-token");
  show("login");
});

// -- sessions ---------------------------------------------------------------

function leaveSession(reason) {
  stopReading();
  declineAll(reason);
  state.session = null;
  store.removeItem("xlr-open");
}

async function listSessions() {
  leaveSession(null);
  $("title").textContent = "xlr";
  $("where").textContent = "";
  show("sessions");
  const list = $("session-list");
  list.replaceChildren();
  try {
    const { sessions } = await api("GET", "/v1/sessions");
    for (const info of sessions) {
      const item = element("li");
      const button = element("button");
      button.append(element("span", "", visible(info.title || "(empty)")));
      const when = new Date(info.updated * 1000).toLocaleString();
      button.append(element("span", "muted", when));
      button.addEventListener("click", () => openSession(info.id));
      item.append(button);
      list.append(item);
    }
    if (!sessions.length) list.append(element("li", "muted", "No saved sessions yet."));
    $("sessions-error").textContent = "";
  } catch (error) {
    if (error.status !== 401) $("sessions-error").textContent = explain(error);
  }
}

$("new-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const tools = $("new-tools").value;
  const cwd = $("new-cwd").value.trim() || null;
  try {
    const created = await api("POST", "/v1/sessions", { tools, cwd });
    await openSession(created.id);
  } catch (error) {
    if (error.status !== 401) $("sessions-error").textContent = explain(error);
  }
});

$("back").addEventListener("click", () => {
  leaveSession("the user left the session");
  listSessions();
});

// -- chat -------------------------------------------------------------------

function addMessage(role, text) {
  const item = element("li", role, text);
  $("messages").append(item);
  scrollDown();
  return item;
}

function renderHistory(messages) {
  $("messages").replaceChildren();
  for (const message of messages) {
    const content = typeof message.content === "string" ? message.content : "";
    if (message.role === "system") continue;
    if (message.role === "user" && content.startsWith(ENV_TAG)) continue;
    if (message.role === "tool") {
      addMessage("tool", clip(content));
    } else if (message.role === "assistant" && message.tool_calls) {
      const names = message.tool_calls.map((call) => call.function?.name).join(", ");
      addMessage("tool", "→ " + visible(names));
    } else if (content.trim()) {
      addMessage(message.role === "user" ? "user" : "assistant", visible(content));
    }
  }
}

async function openSession(id) {
  leaveSession("the user opened another session");
  try {
    const session = await api("GET", "/v1/sessions/" + encodeURIComponent(id));
    state.session = id;
    store.setItem("xlr-open", id);
    $("title").textContent =
      session.title && session.title !== "(empty)" ? visible(session.title) : "New session";
    $("where").textContent = visible([session.tools, session.cwd].filter(Boolean).join(" · "));
    banner("");
    renderHistory(session.messages || []);
    show("chat");
    if (session.turn && session.turn.running) {
      readTurn(id, true); // a turn is still going: pick it up from its start
    } else {
      setBusy(false);
    }
  } catch (error) {
    if (error.status === 401) return; // signedOut() showed the login
    // Deleted, or the daemon is down: never a blank page, back to the list.
    await listSessions();
    $("sessions-error").textContent = explain(error);
  }
}

function setBusy(busy) {
  $("send").disabled = busy;
  $("stop").hidden = !busy;
  $("messages").setAttribute("aria-busy", busy ? "true" : "false");
}

function banner(text) {
  $("chat-banner").textContent = text;
  $("chat-banner").hidden = !text;
}

$("send-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const text = $("input").value;
  const session = state.session;
  // Ctrl+Enter bypasses a disabled button: one turn at a time here too.
  if (!text.trim() || !session || state.reader || $("send").disabled) return;
  setBusy(true);
  banner("");
  try {
    await api("POST", `/v1/sessions/${encodeURIComponent(session)}/messages`, { content: text });
    $("input").value = "";
    addMessage("user", visible(text));
    readTurn(session, false);
  } catch (error) {
    if (error.status === 401) return;
    if (error.code === "turn_running") {
      readTurn(session, true); // another tab of ours started one: follow it
      return;
    }
    setBusy(false);
    banner(explain(error));
  }
});

$("input").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) $("send-form").requestSubmit();
});

$("stop").addEventListener("click", async () => {
  if (!state.session) return;
  try {
    await api("POST", `/v1/sessions/${encodeURIComponent(state.session)}/cancel`);
  } catch (error) {
    if (error.code !== "no_turn" && error.status !== 401) banner(explain(error));
  }
});

// -- events -----------------------------------------------------------------

function stopReading() {
  if (state.reader) {
    state.reader.controller.abort();
    state.reader = null;
    setBusy(false); // the aborted reader's own cleanup no longer owns the view
  }
}

async function readTurn(session, showQuestion) {
  if (state.reader) return;
  const controller = new AbortController();
  const reader = { session, controller };
  state.reader = reader;
  setBusy(true);
  // showQuestion: picked up after a reload, before the turn was saved, so the
  // user's message is not in the history yet. last: the last event seen, so
  // a reconnect resumes after it instead of replaying the turn.
  const turn = { session, answer: null, thinking: null, ended: false, showQuestion, last: null };
  let drops = 0;
  try {
    while (!turn.ended && !controller.signal.aborted) {
      try {
        await stream(turn, controller.signal);
        drops = 0;
        if (turn.ended) break;
        // Closed without saying how the turn ended (daemon stopping, a proxy
        // cutting it): reconnect, as for a drop.
      } catch (error) {
        if (controller.signal.aborted) return;
        if (error instanceof ApiError) {
          if (error.status !== 401) banner(explain(error));
          break;
        }
      }
      drops += 1;
      if (drops > 5) {
        banner("Lost the connection to the daemon.");
        break;
      }
      await new Promise((resolve) => setTimeout(resolve, 500 * drops));
    }
  } finally {
    if (state.reader === reader) {
      state.reader = null;
      setBusy(false);
    }
  }
}

async function stream(turn, signal) {
  const extra = turn.last ? { "Last-Event-ID": turn.last } : {};
  const reply = await fetch(`/v1/sessions/${encodeURIComponent(turn.session)}/events`, {
    headers: headers(extra),
    cache: "no-store",
    signal,
  });
  if (!reply.ok) {
    const error = await failure(reply);
    if (error.status === 401) signedOut();
    throw error;
  }
  const reader = reply.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) return;
    buffer += decoder.decode(value, { stream: true }).replace(/\r\n?/g, "\n");
    let cut;
    while ((cut = buffer.indexOf("\n\n")) >= 0) {
      const frame = buffer.slice(0, cut);
      buffer = buffer.slice(cut + 2);
      let id = null;
      const data = [];
      for (const line of frame.split("\n")) {
        if (line.startsWith("id:")) id = line.slice(3).trimStart();
        else if (line.startsWith("data:")) data.push(line.slice(5).replace(/^ /, ""));
        // ":" comments (keepalives) and "event:" lines need nothing here
      }
      if (!data.length) continue;
      let event;
      try {
        event = JSON.parse(data.join("\n"));
      } catch (_) {
        continue; // one bad frame is not a reason to drop the stream
      }
      if (signal.aborted || turn.session !== state.session) return;
      if (id) turn.last = id;
      handle(event, turn);
      if (turn.ended) return;
    }
  }
}

function handle(event, turn) {
  switch (event.type) {
    case "turn":
      if (turn.showQuestion && event.content) addMessage("user", visible(event.content));
      turn.showQuestion = false;
      break;
    case "text":
      if (!turn.answer) {
        turn.thinking?.remove();
        turn.thinking = null;
        turn.answer = addMessage("assistant", "");
      }
      turn.answer.textContent += visible(event.text);
      scrollDown();
      break;
    case "reasoning":
      if (!turn.answer && !turn.thinking) turn.thinking = addMessage("note thinking", "thinking");
      break;
    case "tool_call":
      // Text before a tool call was the model thinking aloud, not the answer.
      turn.answer = null;
      addMessage("tool", "● " + clip(event.message));
      break;
    case "tool_result":
      addMessage("tool", "⎿ " + clip(event.message));
      break;
    case "denied":
      addMessage("tool", "✗ " + clip(event.message));
      break;
    case "approval":
      ask(event, turn.session);
      break;
    case "approval_resolved":
      settle(event.approval);
      break;
    case "warning":
    case "info":
    case "retry":
      addMessage("note", clip(event.message));
      break;
    case "done":
      turn.thinking?.remove();
      finish(event, turn);
      break;
    case "error":
      turn.thinking?.remove();
      addMessage("note", "Error: " + clip(event.message));
      break;
    case "cancelled":
      turn.thinking?.remove();
      addMessage("note", "Stopped; nothing of this turn was saved.");
      break;
    default:
      break; // "final": nothing to draw
  }
  if (END.has(event.type)) {
    turn.ended = true;
    clearApprovals(); // nothing is pending once a turn ended
  }
}

function finish(event, turn) {
  const final = event.final || "";
  if (!turn.answer && final) turn.answer = addMessage("assistant", visible(final));
  if (!final) {
    const why =
      event.finish_reason === "length"
        ? "The reply ran out of tokens while the model was still reasoning."
        : "The model returned no answer.";
    addMessage("note", why);
  }
  const usage = event.usage || {};
  const parts = [];
  if (usage.prompt_tokens) parts.push(`prompt ${usage.prompt_tokens}`);
  if (usage.cached_tokens !== undefined) parts.push(`cached ${usage.cached_tokens}`);
  if (usage.completion_tokens) parts.push(`completion ${usage.completion_tokens}`);
  if (usage.reasoning_tokens) parts.push(`reasoning ${usage.reasoning_tokens}`);
  if (parts.length) {
    addMessage("note", (event.model ? visible(event.model) + " · " : "") + parts.join(" · "));
  }
}

// -- approvals --------------------------------------------------------------

function approvalPath(session, id) {
  return `/v1/sessions/${encodeURIComponent(session)}/approvals/${encodeURIComponent(id)}`;
}

function ask(event, session) {
  if (state.pending.has(event.approval)) return; // re-sent after a reconnect
  const card = element("div", "approval");
  card.setAttribute("role", "alertdialog");
  const where = event.target ? ` on ${visible(event.target)}` : "";
  const heading = element("strong", "", `Allow ${visible(event.tool)}${where}?`);
  card.append(heading);
  card.append(element("pre", "", visible(event.summary)));
  const row = element("div", "row");
  const allow = element("button", "allow", "Allow");
  const deny = element("button", "deny", "Deny");
  row.append(allow, deny);
  card.append(row);
  const clock = element("p", "muted");
  card.append(clock);
  // Counted down from timeout_s here: the phone's clock may differ from the PC's.
  let left = Math.round(Number(event.timeout_s) || 0);
  const tick = () => {
    clock.textContent = left > 0 ? `Denied by itself in ${left} s if nobody answers.` : "";
    left -= 1;
  };
  tick();
  const timer = left > 0 ? setInterval(tick, 1000) : null;
  const answer = async (value) => {
    allow.disabled = deny.disabled = true;
    try {
      await api("POST", approvalPath(session, event.approval), { allow: value });
    } catch (error) {
      if (error.code === "approval_resolved" || error.status === 401) return;
      allow.disabled = deny.disabled = false; // let the user try again
      banner(explain(error));
    }
  };
  allow.addEventListener("click", () => answer(true));
  deny.addEventListener("click", () => answer(false));
  state.pending.set(event.approval, { card, session, timer });
  $("approvals").append(card);
  scrollDown();
}

function settle(id) {
  const open = state.pending.get(id);
  if (!open) return;
  if (open.timer) clearInterval(open.timer);
  open.card.remove();
  state.pending.delete(id);
}

function clearApprovals() {
  for (const id of [...state.pending.keys()]) settle(id);
}

function declineAll(reason) {
  if (reason && state.token) {
    for (const [id, open] of state.pending) {
      // keepalive: the request survives the page moving on.
      fetch(approvalPath(open.session, id), {
        method: "POST",
        keepalive: true,
        headers: headers({ "Content-Type": "application/json" }),
        body: JSON.stringify({ allow: false, reason }),
      }).catch(() => {});
    }
  }
  clearApprovals();
}

// -- start --------------------------------------------------------------------

if (!state.token) {
  show("login");
} else {
  const open = store.getItem("xlr-open");
  (open ? openSession(open) : listSessions()).catch(() => listSessions());
}
