// SPDX-License-Identifier: MIT
// The thin web client of the local daemon (ADR 0001, #46/#47).
//
// Same origin as the API; no framework, no build step. Rules this file keeps:
// - the token lives in sessionStorage of this tab and goes only in the
//   Authorization header: never in a URL, never in localStorage;
// - everything the model or a tool produced is set with textContent, never
//   parsed as HTML;
// - events are read with fetch() and a ReadableStream (EventSource cannot send
//   the header), resumed with Last-Event-ID after a drop;
// - an approval is answered only by a tap on Allow or Deny. Leaving the
//   session declines what is open; closing or reloading the tab leaves it to
//   the daemon, which re-sends it on reconnect and denies it when nobody
//   comes back within its grace (30 s).
"use strict";

const $ = (id) => document.getElementById(id);
const store = window.sessionStorage;
const ENV_TAG = "<environment_context>";
const END = new Set(["done", "error", "cancelled"]);

const state = {
  token: store.getItem("xlr-token"),
  client: store.getItem("xlr-client") || newClientId(),
  session: null, // the open session's id
  lastEventId: null,
  reading: false,
  pending: new Map(), // approval id -> its card
};
store.setItem("xlr-client", state.client);

function newClientId() {
  const bytes = new Uint8Array(8);
  crypto.getRandomValues(bytes);
  return "web-" + Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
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

async function api(method, path, body, options = {}) {
  const init = { method, headers: headers(), cache: "no-store", ...options };
  if (body !== undefined) {
    init.headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(body);
  }
  const reply = await fetch(path, init);
  if (reply.status === 204) return null;
  let data = null;
  try {
    data = await reply.json();
  } catch (_) {
    data = null;
  }
  if (!reply.ok) {
    const error = (data && data.error) || {};
    throw new ApiError(reply.status, error.code || "", error.message || "HTTP " + reply.status);
  }
  return data;
}

function explain(error) {
  if (!(error instanceof ApiError)) return String(error.message || error);
  if (error.status === 401) return "The token was refused. Paste it again.";
  if (error.code === "controller_attached") return "This session is in use by another client.";
  if (error.code === "busy") return "The console is busy with another session. Try again shortly.";
  return error.message;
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
    $("messages").lastElementChild?.scrollIntoView({ block: "end" });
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
  declineAll("the page forgot its token");
  state.token = null;
  store.removeItem("xlr-token");
  store.removeItem("xlr-open");
  show("login");
});

// -- sessions ---------------------------------------------------------------

async function listSessions() {
  state.session = null;
  store.removeItem("xlr-open");
  $("title").textContent = "xlr";
  show("sessions");
  const list = $("session-list");
  list.replaceChildren();
  try {
    const { sessions } = await api("GET", "/v1/sessions");
    for (const info of sessions) {
      const item = element("li");
      const button = element("button");
      button.append(element("span", "", info.title || "(empty)"));
      const when = new Date(info.updated * 1000).toLocaleString();
      button.append(element("span", "muted", when));
      button.addEventListener("click", () => openSession(info.id));
      item.append(button);
      list.append(item);
    }
    if (!sessions.length) list.append(element("li", "muted", "No saved sessions yet."));
    $("sessions-error").textContent = "";
  } catch (error) {
    if (error.status === 401) return show("login");
    $("sessions-error").textContent = explain(error);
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
    $("sessions-error").textContent = explain(error);
  }
});

$("back").addEventListener("click", () => {
  declineAll("the user left the session");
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
  const list = $("messages");
  list.replaceChildren();
  for (const message of messages) {
    const content = typeof message.content === "string" ? message.content : "";
    if (message.role === "system") continue;
    if (message.role === "user" && content.startsWith(ENV_TAG)) continue;
    if (message.role === "tool") {
      addMessage("tool", content.slice(0, 400));
    } else if (message.role === "assistant" && message.tool_calls) {
      const names = message.tool_calls.map((call) => call.function?.name).join(", ");
      addMessage("tool", "→ " + names);
    } else if (content.trim()) {
      addMessage(message.role === "user" ? "user" : "assistant", content);
    }
  }
}

async function openSession(id) {
  try {
    const session = await api("GET", "/v1/sessions/" + encodeURIComponent(id));
    state.session = id;
    store.setItem("xlr-open", id);
    $("title").textContent =
      session.title && session.title !== "(empty)" ? session.title : "New session";
    $("where").textContent = [session.tools, session.cwd].filter(Boolean).join(" · ");
    $("chat-banner").hidden = true;
    $("approvals").replaceChildren();
    state.pending.clear();
    renderHistory(session.messages || []);
    show("chat");
    if (session.turn && session.turn.running) {
      readTurn(null, true); // a turn is still going: pick it up from its start
    } else {
      setBusy(false);
    }
  } catch (error) {
    if (error.status === 401) return show("login");
    $("sessions-error").textContent = explain(error);
  }
}

function setBusy(busy) {
  $("send").disabled = busy;
  $("stop").hidden = !busy;
}

function banner(text) {
  $("chat-banner").textContent = text;
  $("chat-banner").hidden = !text;
}

$("send-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const text = $("input").value;
  if (!text.trim() || !state.session) return;
  setBusy(true);
  banner("");
  try {
    await api("POST", `/v1/sessions/${encodeURIComponent(state.session)}/messages`, {
      content: text,
    });
    $("input").value = "";
    addMessage("user", text);
    readTurn(null);
  } catch (error) {
    setBusy(false);
    banner(explain(error));
  }
});

$("input").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) $("send-form").requestSubmit();
});

$("stop").addEventListener("click", async () => {
  try {
    await api("POST", `/v1/sessions/${encodeURIComponent(state.session)}/cancel`);
  } catch (error) {
    if (error.code !== "no_turn") banner(explain(error));
  }
});

// -- events -----------------------------------------------------------------

async function readTurn(lastEventId, showQuestion = false) {
  if (state.reading) return;
  state.reading = true;
  setBusy(true);
  const session = state.session;
  // showQuestion: picked up after a reload, before the turn was saved, so the
  // user's message is not in the history yet.
  const turn = { answer: null, thinking: null, ended: false, showQuestion };
  let drops = 0;
  let last = lastEventId;
  try {
    while (!turn.ended && session === state.session) {
      try {
        last = await stream(session, last, turn);
        drops = 0;
        if (!turn.ended) break; // the stream closed after the turn: nothing more
      } catch (error) {
        if (error instanceof ApiError) {
          banner(explain(error));
          break;
        }
        drops += 1; // the network dropped: resume from the last event seen
        if (drops > 5) {
          banner("Lost the connection to the daemon.");
          break;
        }
        await new Promise((resolve) => setTimeout(resolve, 500 * drops));
      }
    }
  } finally {
    state.reading = false;
    if (session === state.session) setBusy(false);
  }
}

async function stream(session, last, turn) {
  const extra = last ? { "Last-Event-ID": last } : {};
  const reply = await fetch(`/v1/sessions/${encodeURIComponent(session)}/events`, {
    headers: headers(extra),
    cache: "no-store",
  });
  if (!reply.ok) {
    let error = {};
    try {
      error = (await reply.json()).error || {};
    } catch (_) {}
    throw new ApiError(reply.status, error.code || "", error.message || "HTTP " + reply.status);
  }
  const reader = reply.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let cut;
    while ((cut = buffer.indexOf("\n\n")) >= 0) {
      const frame = buffer.slice(0, cut);
      buffer = buffer.slice(cut + 2);
      let id = null;
      let data = "";
      for (const line of frame.split("\n")) {
        if (line.startsWith("id: ")) id = line.slice(4);
        else if (line.startsWith("data: ")) data += line.slice(6);
        // ": keepalive" and "event:" lines need nothing here
      }
      if (!data) continue;
      if (id) {
        last = id;
        state.lastEventId = id;
      }
      handle(JSON.parse(data), turn);
    }
  }
  return last;
}

function handle(event, turn) {
  switch (event.type) {
    case "text":
      if (!turn.answer) {
        turn.thinking?.remove();
        turn.thinking = null;
        turn.answer = addMessage("assistant", "");
      }
      turn.answer.textContent += event.text;
      scrollDown();
      break;
    case "reasoning":
      if (!turn.answer && !turn.thinking) turn.thinking = addMessage("note thinking", "thinking");
      break;
    case "tool_call":
      // Text before a tool call was the model thinking aloud, not the answer.
      turn.answer = null;
      addMessage("tool", "● " + event.message);
      break;
    case "tool_result":
      addMessage("tool", "⎿ " + String(event.message).slice(0, 400));
      break;
    case "denied":
      addMessage("tool", "✗ " + event.message);
      break;
    case "approval":
      ask(event);
      break;
    case "approval_resolved":
      state.pending.get(event.approval)?.remove();
      state.pending.delete(event.approval);
      break;
    case "warning":
    case "info":
    case "retry":
      addMessage("note", event.message);
      break;
    case "done":
      turn.thinking?.remove();
      finish(event, turn);
      break;
    case "error":
      turn.thinking?.remove();
      addMessage("note", "Error: " + event.message);
      break;
    case "cancelled":
      turn.thinking?.remove();
      addMessage("note", "Stopped; nothing of this turn was saved.");
      break;
    case "turn":
      if (turn.showQuestion && event.content) addMessage("user", event.content);
      turn.showQuestion = false;
      break;
    default:
      break; // "final": nothing to draw
  }
  if (END.has(event.type)) {
    turn.ended = true;
    declineAll(null); // nothing is pending once a turn ended
  }
}

function finish(event, turn) {
  const final = event.final || "";
  if (!turn.answer && final) turn.answer = addMessage("assistant", final);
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
  if (parts.length) addMessage("note", (event.model ? event.model + " · " : "") + parts.join(" · "));
}

// -- approvals --------------------------------------------------------------

function ask(event) {
  if (state.pending.has(event.approval)) return; // re-sent after a reconnect
  const card = element("div", "approval");
  card.append(element("strong", "", `Allow ${event.tool}` + (event.target ? ` on ${event.target}` : "") + "?"));
  card.append(element("pre", "", event.summary || ""));
  const row = element("div", "row");
  const allow = element("button", "", "Allow");
  const deny = element("button", "deny", "Deny");
  row.append(allow, deny);
  card.append(row);
  if (event.expires_at) {
    const left = Math.max(0, Math.round(event.expires_at - Date.now() / 1000));
    card.append(element("p", "muted", `Denied by itself in ${left} s if nobody answers.`));
  }
  const answer = async (value) => {
    allow.disabled = deny.disabled = true;
    try {
      await api("POST", approvalPath(event.approval), { allow: value });
    } catch (error) {
      if (error.code !== "approval_resolved") banner(explain(error));
    }
  };
  allow.addEventListener("click", () => answer(true));
  deny.addEventListener("click", () => answer(false));
  state.pending.set(event.approval, card);
  $("approvals").append(card);
  card.scrollIntoView({ block: "end" });
}

function approvalPath(id) {
  return `/v1/sessions/${encodeURIComponent(state.session)}/approvals/${encodeURIComponent(id)}`;
}

function declineAll(reason) {
  if (reason && state.session && state.token) {
    for (const id of state.pending.keys()) {
      // keepalive: the request survives the page being closed.
      fetch(approvalPath(id), {
        method: "POST",
        keepalive: true,
        headers: headers({ "Content-Type": "application/json" }),
        body: JSON.stringify({ allow: false, reason }),
      }).catch(() => {});
    }
  }
  for (const card of state.pending.values()) card.remove();
  state.pending.clear();
}

// -- start --------------------------------------------------------------------

if (!state.token) {
  show("login");
} else {
  const open = store.getItem("xlr-open");
  (open ? openSession(open) : listSessions()).catch(() => show("login"));
}
