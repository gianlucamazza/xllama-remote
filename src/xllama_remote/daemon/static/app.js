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
//   comes back within its grace (30 s);
// - model, tools and delete go through the daemon, which applies the REPL's
//   rules (#71): a refused model keeps the old one, a tool profile needs a
//   trusted folder; the page shows the daemon's reason. Delete is confirmed
//   in the page, never with a browser dialog.
"use strict";

const $ = (id) => document.getElementById(id);
const store = window.sessionStorage;
const ENV_TAG = "<environment_context>";
const END = new Set(["done", "error", "cancelled"]);
const PREVIEW = 400; // characters of a tool line shown
const TOOL_PROFILES = [
  ["none", "Chat (no tools)"],
  ["read", "Read files"],
  ["edit", "Edit files"],
  ["shell", "Shell"],
];

const state = {
  token: store.getItem("xlr-token"),
  client: tabClientId(),
  session: null, // the open session's id
  info: null, // { model, tools, cwd } of the open session, as the daemon last said
  models: [], // GET /v1/models rows for the picker
  busy: false, // a turn is being posted or read
  updating: null, // the session whose PATCH or DELETE is on its way
  confirming: false, // the delete confirmation is open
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
  if (error.code === "busy") return "The console queue is full. Try again shortly.";
  return visible(error.message); // it may quote a folder name or a model id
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
  state.info = null;
  state.models = [];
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
    state.info = { model: session.model, tools: session.tools || "none", cwd: session.cwd };
    resetSettings();
    banner("");
    showShell(null);
    if (state.info.tools !== "none") loadShell(id);
    renderHistory(session.messages || []);
    show("chat");
    if (session.turn && session.turn.running) {
      readTurn(id, true); // a turn is still going: pick it up from its start
    } else {
      setBusy(false);
    }
    loadModels(id);
  } catch (error) {
    if (error.status === 401) return; // signedOut() showed the login
    // Deleted, or the daemon is down: never a blank page, back to the list.
    await listSessions();
    $("sessions-error").textContent = explain(error);
  }
}

function setBusy(busy) {
  state.busy = busy;
  $("stop").hidden = !busy;
  $("messages").setAttribute("aria-busy", busy ? "true" : "false");
  syncControls();
}

// A change of another session (left while it was on its way) locks nothing here.
function changing() {
  return state.updating !== null && state.updating === state.session;
}

// One thing at a time on a session: no change while a turn runs (the daemon
// would say turn_running), no message while a change is on its way.
function syncControls() {
  $("send").disabled = state.busy || changing() || state.confirming;
  const locked = state.busy || changing() || !state.session;
  for (const id of ["model", "tools", "cwd", "tools-apply", "delete", "delete-yes", "delete-no"]) {
    $(id).disabled = locked;
  }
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

// -- model, tools, delete (#71) --------------------------------------------

function sessionPath(session) {
  return "/v1/sessions/" + encodeURIComponent(session);
}

// Whether run_shell runs in a sandbox on the PC ("shell" in the session's
// state; null: its tools have no run_shell). The daemon's own terminal is not
// where a phone looks, so a command is never approved here without knowing.
function showShell(shell) {
  let text = "";
  if (shell && shell.confined === false) {
    const reason = shell.reason ? " (" + visible(shell.reason) + ")" : "";
    text = shell.refused
      ? "Shell commands are refused: there is no sandbox on the PC" + reason + "."
      : "Shell commands run without an OS sandbox on the PC" + reason + ".";
  }
  $("shell-note").textContent = text;
  $("shell-note").hidden = !text;
}

async function loadShell(session) {
  try {
    const reply = await api("GET", sessionPath(session) + "/state");
    if (state.session === session) showShell(reply.shell);
  } catch {
    // Nothing to draw: a turn reports whatever keeps the session from opening.
  }
}

function settingsError(text) {
  $("settings-error").textContent = text;
}

function showWhere() {
  const info = state.info || {};
  const tools = info.tools && info.tools !== "none" ? info.tools : null;
  $("where").textContent = visible([info.model, tools, info.cwd].filter(Boolean).join(" · "));
}

function resetSettings() {
  settingsError("");
  $("model-note").textContent = "";
  askDelete(false);
  renderModels();
  renderTools();
  showWhere();
}

function option(value, label, disabled = false) {
  const node = element("option", "", label);
  node.value = value;
  node.disabled = disabled;
  return node;
}

// The same model as harness/model_choice.validate matches it: case aside, and
// a bare name for a listed "name:latest" (Ollama).
function sameModel(a, b) {
  const base = (id) => String(id ?? "").toLowerCase().replace(/:latest$/, "");
  return Boolean(a) && Boolean(b) && base(a) === base(b);
}

// The rows of the REPL's /model: chat models, the active one first; on xllama
// also catalogue models not downloaded yet, shown but not selectable.
function renderModels() {
  const select = $("model");
  const model = state.info ? state.info.model : null;
  const listed = state.models.find((row) => sameModel(row.id, model));
  const current = listed ? listed.id : model; // the backend's spelling
  select.replaceChildren();
  if (!listed) {
    // Not listed (or nothing listed): still the one in use. null: the daemon
    // picks one when the session first opens.
    select.append(option(current || "", current ? visible(current) : "Default model"));
  }
  for (const row of state.models) {
    const marks = [];
    if (row.active) marks.push("active");
    if (row.suggestion) marks.push(visible(row.suggestion));
    // A model trained on the console (xllama #1072): what it was trained from.
    if (row.origin === "trained") {
      marks.push(row.trained_from ? "trained from " + visible(row.trained_from) : "trained on the console");
    }
    if (!row.on_backend) marks.push(row.pullable === false ? "cannot download now" : "not downloaded");
    let label = visible(row.id);
    if (row.display && row.display !== row.id) label += " · " + visible(row.display);
    if (marks.length) label += " (" + marks.join(", ") + ")";
    select.append(option(row.id, label, !row.on_backend));
  }
  select.value = current || "";
}

function renderTools() {
  const select = $("tools");
  const current = state.info ? state.info.tools : "none";
  select.replaceChildren();
  for (const [value, label] of TOOL_PROFILES) select.append(option(value, label));
  // A profile set elsewhere (the REPL's /tools web, all): shown as it is.
  if (!TOOL_PROFILES.some(([value]) => value === current)) {
    select.append(option(current, visible(current)));
  }
  select.value = current;
  $("cwd").value = state.info && state.info.cwd ? state.info.cwd : "";
}

async function loadModels(session) {
  try {
    const { models } = await api("GET", "/v1/models");
    if (state.session !== session) return;
    state.models = models;
    renderModels();
    $("model-note").textContent = models.length
      ? ""
      : "The backend lists no models: the session keeps the one it has.";
  } catch (error) {
    if (state.session !== session || error.status === 401) return;
    state.models = [];
    renderModels();
    $("model-note").textContent =
      error.code === "backend_error"
        ? "The backend could not list its models: " + explain(error)
        : explain(error);
  }
}

// What a PATCH answered is the session now: model, tools and folder as applied.
function applied(reply) {
  state.info = { model: reply.model, tools: reply.tools || "none", cwd: reply.cwd };
  showShell(reply.shell);
  renderModels();
  renderTools();
  showWhere();
}

function startChange(session) {
  state.updating = session;
  syncControls();
}

function endChange(session) {
  if (state.updating === session) state.updating = null;
  syncControls();
}

async function update(session, changes) {
  startChange(session);
  try {
    const reply = await api("PATCH", sessionPath(session), changes);
    if (state.session === session) applied(reply);
    return reply;
  } finally {
    endChange(session);
  }
}

$("model").addEventListener("change", async () => {
  const session = state.session;
  const wanted = $("model").value;
  if (!session || !state.info || !wanted || sameModel(wanted, state.info.model)) return;
  if (state.busy || changing()) return renderModels();
  settingsError("");
  try {
    const reply = await update(session, { model: wanted });
    if (state.session !== session) return;
    const done = reply.switch || {};
    if (!done.ok) {
      settingsError(visible(done.error || "The model was not changed."));
      return;
    }
    addMessage("note", "model: " + visible(reply.model));
    for (const line of [...(done.notes || []), ...(done.warnings || [])]) {
      addMessage("note", clip(line));
    }
    loadModels(session); // what the backend has active may have changed
  } catch (error) {
    if (state.session !== session || error.status === 401) return;
    renderModels(); // back to the model in use
    settingsError(explain(error));
  }
});

$("tools-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const session = state.session;
  if (!session || state.busy || changing()) return;
  const changes = { tools: $("tools").value };
  const cwd = $("cwd").value.trim();
  if (cwd) changes.cwd = cwd;
  settingsError("");
  try {
    const reply = await update(session, changes);
    if (state.session !== session) return;
    const where = reply.cwd ? " in " + visible(reply.cwd) : "";
    addMessage("note", "tools: " + visible(reply.tools) + where);
  } catch (error) {
    // The form keeps what was typed (a folder to trust first, say); the
    // header line shows what the session has.
    if (state.session !== session || error.status === 401) return;
    settingsError(explain(error));
  }
});

function askDelete(open) {
  state.confirming = open;
  $("delete-confirm").hidden = !open;
  $("delete").hidden = open;
  syncControls(); // no message is sent while the question is open
}

$("delete").addEventListener("click", () => {
  if (!state.session || state.busy || changing()) return;
  settingsError("");
  askDelete(true);
  $("delete-no").focus(); // into the dialog, on the safe answer
});

$("delete-no").addEventListener("click", () => {
  askDelete(false);
  $("delete").focus();
});

$("delete-yes").addEventListener("click", async () => {
  const session = state.session;
  if (!session || state.busy || changing()) return;
  startChange(session);
  let gone = null; // null: deleted; else the message for the list
  try {
    await api("DELETE", sessionPath(session));
  } catch (error) {
    if (error.status === 401) return;
    if (error.code !== "not_found") {
      if (state.session === session) {
        askDelete(false);
        settingsError(explain(error));
      }
      return;
    }
    gone = "That session was already deleted.";
  } finally {
    endChange(session);
  }
  if (state.session !== session) return;
  leaveSession(null);
  await listSessions();
  if (gone) $("sessions-error").textContent = gone;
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
  const turn = {
    session, answer: null, thinking: null, queue: null, ended: false, showQuestion, last: null,
  };
  let drops = 0;
  try {
    while (!turn.ended && !controller.signal.aborted) {
      const before = turn.last;
      try {
        await stream(turn, controller.signal);
        if (turn.ended) break;
        // Closed without saying how the turn ended (daemon stopping, a proxy
        // cutting it): reconnect, as for a drop. Only a stream that brought
        // new events starts the count again; one that keeps closing empty
        // ends with the banner below instead of reconnecting forever.
        if (turn.last !== before) drops = 0;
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

// A turn waiting for the console behind another session's requests: one
// note, updated while it waits and removed once the turn is admitted.
function queued(turn, ahead) {
  if (!(ahead > 0)) {
    turn.queue?.remove();
    turn.queue = null;
    return;
  }
  const text = `Waiting for the console (${Number(ahead)} ahead)…`;
  if (turn.queue) turn.queue.textContent = text;
  else turn.queue = addMessage("note queue", text);
}

function handle(event, turn) {
  if (END.has(event.type)) queued(turn, 0); // an end while waiting: no stale note
  switch (event.type) {
    case "queue":
      queued(turn, event.ahead);
      break;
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
      turn.warned = true; // an agent turn says why it stopped: finish adds nothing
      addMessage("note", clip(event.message));
      break;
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
      if (event.code === "queue_timeout") addMessage("note", clip(event.message));
      else addMessage("note", "Error: " + clip(event.message));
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
  // The session's model, not event.model (the name the backend's reply
  // gave, which may be a dated id or an alias): a new session gets its model
  // when it first opens.
  if (typeof event.session_model === "string" && event.session_model && state.info) {
    state.info.model = event.session_model;
    renderModels();
    showWhere();
  }
  if (!turn.answer && final) turn.answer = addMessage("assistant", visible(final));
  // A plain-chat reply cut off at max_tokens is not a complete answer (the
  // CLI says so too); an agent turn has already said why it stopped.
  if (final && event.stopped === "truncated" && !turn.warned) {
    addMessage("note", "The reply hit max_tokens: it may be cut off.");
  }
  if (!final && !turn.warned) {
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
