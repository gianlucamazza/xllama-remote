// SPDX-License-Identifier: MIT
// Behaviour checks of the web client (#46/#47/#71), run by tests/daemon/test_web.py.
"use strict";
const assert = require("assert");
const { makeEnv, json, sse, frame, tick } = require("./harness.js");
const APP = process.argv[2];
const TOKEN = "t".repeat(43);

function session(id, running = false, extra = {}) {
  return json(200, { id, title: id, model: "m", tools: "none", cwd: null, messages: [],
                     turn: running ? { number: 1, running: true } : null, ...extra });
}

const MODELS = [
  { id: "m", display: null, active: true, on_backend: true },
  { id: "big", display: "Big Model", active: false, on_backend: true },
  { id: "later", display: null, active: false, on_backend: false },
];
const isPatch = (path) => (p, i) => p === path && i.method === "PATCH";
const isDelete = (path) => (p, i) => p === path && i.method === "DELETE";
const isGet = (path) => (p, i) => p === path && (i.method || "GET") === "GET";
const sent = (env, method) => env.log.filter((r) => r.method === method);
// The state a PATCH answers with (daemon/service.py Service._state).
const stateOf = (over = {}) => ({ model: "m", tools: "none", cwd: null, mode: "default", ...over });

function boot(opts = {}) {
  const env = makeEnv({ "xlr-token": TOKEN, ...(opts.store || {}) }, opts.windowName || "");
  env.streams = [];
  env.routes.push([(p) => p === "/v1/sessions", () => json(200, { sessions: [] })]);
  env.routes.push([(p) => p === "/v1/models", () => json(200, { models: opts.models || [] })]);
  env.routes.push([(p, i) => /\/events$/.test(p), (p, i) => {
    const s = sse(i); s.path = p; s.lastId = (i.headers || {})["Last-Event-ID"] || null;
    env.streams.push(s); return s.reply;
  }]);
  for (const r of opts.routes || []) env.routes.unshift(r);
  env.run(APP);
  return env;
}

const checks = {
  async "a stream is aborted when the view leaves its session"() {
    const env = boot({ store: { "xlr-open": "A" }, routes: [
      [(p) => p === "/v1/sessions/A", () => session("A", true)],
      [(p) => p === "/v1/sessions/B", () => session("B")],
    ] });
    await tick();
    assert.strictEqual(env.streams.length, 1);
    await env.get("back").fire("click");
    await tick();
    // An event of A arriving after leaving must not be drawn anywhere.
    env.streams[0].push(frame("e.1-1", { type: "text", text: "LEAK" }));
    await tick();
    assert.ok(!env.get("messages").textContent.includes("LEAK"));
    assert.strictEqual(env.get("send").disabled, false);
  },

  async "a reconnect resumes after the last event instead of replaying"() {
    const env = boot({ store: { "xlr-open": "A" }, routes: [
      [(p) => p === "/v1/sessions/A", () => session("A", true)],
    ] });
    await tick();
    const first = env.streams[0];
    first.push(frame("e.1-0", { type: "turn" }) + frame("e.1-1", { type: "text", text: "Hello" }));
    await tick();
    first.fail();
    await tick(700);
    assert.strictEqual(env.streams.length, 2);
    assert.strictEqual(env.streams[1].lastId, "e.1-1");
    env.streams[1].push(frame("e.1-2", { type: "text", text: " world" }) +
                        frame("e.1-3", { type: "done", final: "Hello world" }));
    await tick();
    const text = env.get("messages").textContent;
    assert.strictEqual(text.split("Hello").length - 1, 1, text);
  },

  async "streams that keep closing without events stop after a few tries"() {
    const env = boot({ store: { "xlr-open": "A" }, routes: [
      [(p) => p === "/v1/sessions/A", () => session("A", true)],
    ] });
    await tick();
    // Each one closes cleanly at once, with nothing new (no "done" either).
    for (let i = 0; i < 8; i++) {
      const open = env.streams.length;
      env.streams[open - 1].end();
      await tick(500 * (i + 1) + 100);
      if (env.streams.length === open) break;
    }
    assert.strictEqual(env.streams.length, 6);  // the first and 5 retries, not forever
    assert.ok(env.get("chat-banner").textContent.includes("Lost the connection"));
    assert.strictEqual(env.get("send").disabled, false);
  },

  async "a session that cannot open leads back to the list, never a blank page"() {
    const env = boot({ store: { "xlr-open": "gone" }, routes: [
      [(p) => p === "/v1/sessions/gone", () => json(404, { error: { code: "not_found", message: "no" } })],
    ] });
    await tick();
    assert.strictEqual(env.get("sessions").hidden, false);
    assert.strictEqual(env.storage.get("xlr-open"), undefined);
  },

  async "a refused token goes back to the login and forgets it"() {
    const env = boot({ routes: [
      [(p) => p === "/v1/sessions", () => json(401, { error: { code: "unauthorized" } })],
    ] });
    await tick();
    assert.strictEqual(env.get("login").hidden, false);
    assert.strictEqual(env.storage.has("xlr-token"), false);
  },

  async "Ctrl+Enter while a turn runs sends nothing"() {
    const env = boot({ store: { "xlr-open": "A" }, routes: [
      [(p) => p === "/v1/sessions/A", () => session("A", true)],
    ] });
    await tick();
    env.get("input").value = "again";
    await env.get("send-form").fire("submit");
    assert.strictEqual(env.log.filter((r) => r.path.endsWith("/messages")).length, 0);
    assert.strictEqual(env.get("stop").hidden, false);
  },

  async "an approval answers to the session it came from, only on a tap"() {
    const env = boot({ store: { "xlr-open": "A" }, routes: [
      [(p) => p === "/v1/sessions/A", () => session("A", true)],
      [(p) => p.includes("/approvals/"), () => ({ ok: true, status: 204, json: async () => null })],
    ] });
    await tick();
    env.streams[0].push(frame("e.1-0", { type: "approval", approval: "ap1", tool: "run_shell",
      target: ".", summary: "rm -rf ‮fdp.txt", timeout_s: 300 }));
    await tick();
    const card = env.get("approvals").children[0];
    assert.ok(card.textContent.includes("⟨U+202E⟩"), card.textContent); // shown, not applied
    assert.strictEqual(env.log.filter((r) => r.path.includes("/approvals/")).length, 0);
    const allow = card.find((n) => n.className === "allow");
    await allow.fire("click");
    const sent = env.log.filter((r) => r.path.includes("/approvals/"));
    assert.strictEqual(sent.length, 1);
    assert.strictEqual(sent[0].path, "/v1/sessions/A/approvals/ap1");
    assert.deepStrictEqual(JSON.parse(sent[0].body), { allow: true });
  },

  async "CRLF and split frames parse; a bad frame does not end the stream"() {
    const env = boot({ store: { "xlr-open": "A" }, routes: [
      [(p) => p === "/v1/sessions/A", () => session("A", true)],
    ] });
    await tick();
    const s = env.streams[0];
    s.push('id: e.1-0\r\ndata: {"type":"te');
    s.push('xt","text":"a"}\r\n\r\ndata: {broken\r\n\r\n');
    s.push(frame("e.1-2", { type: "text", text: "b" }) + frame("e.1-3", { type: "done", final: "ab" }));
    await tick();
    assert.ok(env.get("messages").textContent.includes("ab"));
    assert.strictEqual(env.streams.length, 1);
  },

  async "the model picker lists the backend's chat models and switches by PATCH"() {
    const env = boot({ store: { "xlr-open": "A" }, models: MODELS, routes: [
      [isGet("/v1/sessions/A"), () => session("A")],
      [isPatch("/v1/sessions/A"), () => json(200, { ...stateOf({ model: "big" }),
        switch: { ok: true, error: null, notes: ["the console loads it now"], warnings: [],
                  previous: "m" } })],
    ] });
    await tick();
    const select = env.get("model");
    assert.deepStrictEqual(select.children.map((o) => o.value), ["m", "big", "later"]);
    assert.strictEqual(select.value, "m");
    assert.ok(select.children[1].textContent.includes("Big Model"));
    assert.strictEqual(select.children[2].disabled, true); // not downloaded: not selectable
    select.value = "big";
    await select.fire("change");
    const patches = sent(env, "PATCH");
    assert.strictEqual(patches.length, 1);
    assert.deepStrictEqual(JSON.parse(patches[0].body), { model: "big" });
    assert.strictEqual(patches[0].headers["X-Xlr-Client"], env.storage.get("xlr-client"));
    assert.strictEqual(select.value, "big");
    assert.ok(env.get("where").textContent.includes("big"));
    const notes = env.get("messages").textContent;
    assert.ok(notes.includes("model: big") && notes.includes("the console loads it now"), notes);
    assert.strictEqual(env.get("settings-error").textContent, "");
    // The list is read again: what the backend has active may have changed.
    assert.strictEqual(env.log.filter((r) => r.path === "/v1/models").length, 2);
  },

  async "catalogue suggestions label options without changing the saved model"() {
    const models = MODELS.map((row) => row.id === "later"
      ? { ...row, suggestion: "Larger chat model" }
      : row);
    const env = boot({ store: { "xlr-open": "A" }, models, routes: [
      [isGet("/v1/sessions/A"), () => session("A")],
    ] });
    await tick();
    const select = env.get("model");
    assert.ok(select.children.some((o) => o.textContent.includes("Larger chat model")));
    assert.strictEqual(select.value, "m");
  },

  async "a model trained on the console says what it was trained from"() {
    const models = [
      ...MODELS,
      { id: "personalized", display: "Personalized", active: false, on_backend: true,
        origin: "trained", trained_from: "lfm25-350m" },
      { id: "own", display: null, active: false, on_backend: true, origin: "trained",
        trained_from: null },
    ];
    const env = boot({ store: { "xlr-open": "A" }, models, routes: [
      [isGet("/v1/sessions/A"), () => session("A")],
    ] });
    await tick();
    const labels = env.get("model").children.map((o) => o.textContent);
    assert.ok(labels[3].includes("Personalized") && labels[3].includes("trained from lfm25-350m"),
      labels[3]);
    assert.ok(labels[4].includes("trained on the console"), labels[4]);
    // Rows without an origin (an older console) are labelled as before.
    assert.ok(!labels[1].includes("trained"), labels[1]);
  },

  async "the session's model matches a listed one ignoring case and :latest"() {
    const env = boot({ store: { "xlr-open": "A" }, models: MODELS, routes: [
      [isGet("/v1/sessions/A"), () => session("A", false, { model: "M:latest" })],
    ] });
    await tick();
    assert.deepStrictEqual(env.get("model").children.map((o) => o.value), ["m", "big", "later"]);
    assert.strictEqual(env.get("model").value, "m");
  },

  async "a model list the backend cannot give is said, not shown as empty"() {
    const env = boot({ store: { "xlr-open": "A" }, routes: [
      [isGet("/v1/sessions/A"), () => session("A")],
      [(p) => p === "/v1/models", () => json(502, { error: { code: "backend_error",
        message: "The backend cannot be reached." } })],
    ] });
    await tick();
    const note = env.get("model-note").textContent;
    assert.ok(note.includes("could not list its models"), note);
    assert.ok(!note.includes("lists no models"), note);
    assert.deepStrictEqual(env.get("model").children.map((o) => o.value), ["m"]);
  },

  async "leaving during a change: the late reply touches nothing, the next session is free"() {
    let release;
    const held = new Promise((resolve) => { release = resolve; });
    const env = boot({ store: { "xlr-open": "A" }, models: MODELS, routes: [
      [isGet("/v1/sessions/A"), () => session("A")],
      [isGet("/v1/sessions/B"), () => session("B", false, { tools: "read", cwd: "/b" })],
      [isPatch("/v1/sessions/A"), () => held],
      [(p) => p === "/v1/sessions", () => json(200, { sessions: [{ id: "B", title: "B",
                                                                    updated: 1 }] })],
    ] });
    await tick();
    env.get("tools").value = "edit";
    env.get("cwd").value = "/a";
    const pending = env.get("tools-form").fire("submit");
    await tick();
    assert.strictEqual(env.get("tools-apply").disabled, true);
    await env.get("back").fire("click");
    await tick();
    await env.get("session-list").children[0].children[0].fire("click");
    await tick();
    for (const id of ["model", "tools", "tools-apply", "delete", "send"]) {
      assert.strictEqual(env.get(id).disabled, false, id);
    }
    release(json(200, stateOf({ tools: "edit", cwd: "/a" })));
    await pending;
    await tick();
    assert.strictEqual(env.get("where").textContent, "m · read · /b");
    assert.strictEqual(env.get("tools").value, "read");
    assert.ok(!env.get("messages").textContent.includes("tools: edit"));
    assert.strictEqual(env.get("send").disabled, false);
  },

  async "a model the daemon refuses keeps the old one and says why"() {
    const env = boot({ store: { "xlr-open": "A" }, models: MODELS, routes: [
      [isGet("/v1/sessions/A"), () => session("A")],
      [isPatch("/v1/sessions/A"), () => json(200, { ...stateOf(),
        switch: { ok: false, error: "big is not on this console (model unchanged)", notes: [],
                  warnings: [], previous: "m" } })],
    ] });
    await tick();
    const select = env.get("model");
    select.value = "big";
    await select.fire("change");
    assert.strictEqual(select.value, "m");
    assert.ok(env.get("settings-error").textContent.includes("model unchanged"));
    assert.ok(!env.get("messages").textContent.includes("model:"));
    assert.ok(env.get("where").textContent.startsWith("m"));
  },

  async "a switch the daemon refuses with an error puts the old model back"() {
    const env = boot({ store: { "xlr-open": "A" }, models: MODELS, routes: [
      [isGet("/v1/sessions/A"), () => session("A")],
      [isPatch("/v1/sessions/A"), () => json(409, { error: { code: "controller_attached",
        message: "Another client is attached to this session; it is in use." } })],
    ] });
    await tick();
    const select = env.get("model");
    select.value = "big";
    await select.fire("change");
    assert.strictEqual(select.value, "m");
    assert.ok(env.get("settings-error").textContent.includes("in use by another client"));
    assert.strictEqual(env.get("send").disabled, false); // the page is usable again
  },

  async "tools need a trusted folder: the daemon's reason is shown, the session unchanged"() {
    let reply = json(409, { error: { code: "untrusted_cwd",
      message: "/w‮x is not a trusted folder for tools; run `xlr trust /w`." } });
    const env = boot({ store: { "xlr-open": "A" }, routes: [
      [isGet("/v1/sessions/A"), () => session("A")],
      [isPatch("/v1/sessions/A"), () => reply],
    ] });
    await tick();
    assert.deepStrictEqual(env.get("tools").children.map((o) => o.value),
                           ["none", "read", "edit", "shell"]);
    env.get("tools").value = "edit";
    env.get("cwd").value = " /w ";
    await env.get("tools-form").fire("submit");
    assert.deepStrictEqual(JSON.parse(sent(env, "PATCH")[0].body), { tools: "edit", cwd: "/w" });
    assert.ok(env.get("settings-error").textContent.includes("xlr trust /w"));
    assert.ok(env.get("settings-error").textContent.includes("/w⟨U+202E⟩x")); // shown, not applied
    assert.ok(!env.get("where").textContent.includes("edit"));
    assert.strictEqual(env.get("cwd").value, " /w "); // kept to try again after `xlr trust`
    reply = json(200, stateOf({ tools: "edit", cwd: "/w" }));
    await env.get("tools-form").fire("submit");
    assert.strictEqual(env.get("settings-error").textContent, "");
    assert.strictEqual(env.get("where").textContent, "m · edit · /w");
    assert.ok(env.get("messages").textContent.includes("tools: edit in /w"));
  },

  async "a profile set elsewhere is shown as it is"() {
    const env = boot({ store: { "xlr-open": "A" }, routes: [
      [isGet("/v1/sessions/A"), () => session("A", false, { tools: "web", cwd: "/w" })],
    ] });
    await tick();
    assert.strictEqual(env.get("tools").value, "web");
    assert.ok(env.get("tools").children.some((o) => o.value === "web"));
    assert.strictEqual(env.get("cwd").value, "/w");
  },

  async "delete asks in the page first; Keep sends nothing, Delete goes back to the list"() {
    let listed = [{ id: "A", title: "A", updated: 1 }];
    const env = boot({ store: { "xlr-open": "A" }, routes: [
      [isGet("/v1/sessions/A"), () => session("A")],
      [isDelete("/v1/sessions/A"), () => { listed = []; return { ok: true, status: 204,
                                                                  json: async () => null }; }],
      [(p) => p === "/v1/sessions", () => json(200, { sessions: listed })],
    ] });
    await tick();
    assert.strictEqual(env.get("delete-confirm").hidden, true);
    await env.get("delete").fire("click");
    assert.strictEqual(env.get("delete-confirm").hidden, false);
    assert.strictEqual(env.focused(), env.get("delete-no")); // focus on the safe answer
    assert.strictEqual(env.get("send").disabled, true); // no message while it is asked
    env.get("input").value = "hi";
    await env.get("send-form").fire("submit");
    assert.strictEqual(env.log.filter((r) => r.path.endsWith("/messages")).length, 0);
    assert.strictEqual(sent(env, "DELETE").length, 0);
    await env.get("delete-no").fire("click");
    assert.strictEqual(env.get("delete-confirm").hidden, true);
    assert.strictEqual(env.focused(), env.get("delete"));
    assert.strictEqual(env.get("send").disabled, false);
    assert.strictEqual(sent(env, "DELETE").length, 0);
    await env.get("delete").fire("click");
    await env.get("delete-yes").fire("click");
    await tick();
    assert.strictEqual(sent(env, "DELETE").length, 1);
    assert.strictEqual(sent(env, "DELETE")[0].path, "/v1/sessions/A");
    assert.strictEqual(env.get("sessions").hidden, false);
    assert.strictEqual(env.storage.get("xlr-open"), undefined);
    assert.ok(env.get("session-list").textContent.includes("No saved sessions"));
  },

  async "a delete the daemon refuses stays in the session and says why"() {
    const env = boot({ store: { "xlr-open": "A" }, routes: [
      [isGet("/v1/sessions/A"), () => session("A")],
      [isDelete("/v1/sessions/A"), () => json(409, { error: { code: "turn_running",
        message: "A turn is running; cancel it first." } })],
    ] });
    await tick();
    await env.get("delete").fire("click");
    await env.get("delete-yes").fire("click");
    assert.strictEqual(env.get("chat").hidden, false);
    assert.strictEqual(env.get("delete-confirm").hidden, true);
    assert.ok(env.get("settings-error").textContent.includes("cancel it first"));
  },

  async "nothing changes the session while a turn runs"() {
    const env = boot({ store: { "xlr-open": "A" }, models: MODELS, routes: [
      [isGet("/v1/sessions/A"), () => session("A", true)],
    ] });
    await tick();
    for (const id of ["model", "tools", "tools-apply", "delete"]) {
      assert.strictEqual(env.get(id).disabled, true, id);
    }
    await env.get("tools-form").fire("submit");
    await env.get("delete").fire("click");
    assert.strictEqual(env.get("delete-confirm").hidden, true);
    // model: what the backend's reply named (a dated id); session_model: the session's.
    env.streams[0].push(frame("e.1-0", { type: "done", final: "ok", model: "big-2026-01-01",
                                         session_model: "big" }));
    await tick();
    assert.strictEqual(sent(env, "PATCH").length + sent(env, "DELETE").length, 0);
    assert.strictEqual(env.get("model").disabled, false);
    assert.strictEqual(env.get("model").value, "big"); // the session's model
    assert.deepStrictEqual(env.get("model").children.map((o) => o.value), ["m", "big", "later"]);
    assert.ok(!env.get("where").textContent.includes("2026"));
  },

  async "a chat reply cut off at max_tokens says so, an agent turn's warning is not repeated"() {
    const run = async (...events) => {
      const env = boot({ store: { "xlr-open": "A" }, routes: [
        [(p) => p === "/v1/sessions/A", () => session("A", true)],
      ] });
      await tick();
      env.streams[0].push(events.map((e, i) => frame(`e.1-${i}`, e)).join(""));
      await tick();
      return env.get("messages").textContent;
    };
    const cut = { type: "done", stopped: "truncated", finish_reason: "length" };
    let text = await run({ type: "turn" }, { ...cut, final: "Half an ans" });
    assert.ok(text.includes("Half an ans") && text.includes("hit max_tokens"), text);

    text = await run({ type: "turn" },
                     { type: "warning", message: "the reply was cut off at max_tokens (512)" },
                     { ...cut, final: "Other half" });
    assert.ok(text.includes("cut off at max_tokens (512)") && !text.includes("hit max_tokens"), text);

    text = await run({ type: "turn" },
                     { type: "warning", message: "invalid reply: text where a tool call was required: x" },
                     { type: "done", final: "", stopped: "invalid_reply" });
    assert.ok(text.includes("invalid reply") && !text.includes("returned no answer"), text);
  },

  async "an unconfined sandbox warning is shown as a note"() {
    const env = boot({ store: { "xlr-open": "A" }, routes: [
      [(p) => p === "/v1/sessions/A", () => session("A", true)],
    ] });
    await tick();
    env.streams[0].push(
      frame("e.1-0", { type: "turn" }) +
      frame("e.1-1", { type: "warning",
        message: "shell commands run without an OS sandbox (no bwrap); set [agent] sandbox = \"off\" to silence this or \"bwrap\" to require it." }) +
      frame("e.1-2", { type: "done", final: "ok", stopped: "done" })
    );
    await tick();
    const text = env.get("messages").textContent;
    assert.ok(text.includes("without an OS sandbox") && text.includes("no bwrap"), text);
  },

  async "an unconfined shell on the PC is shown from the session state (#170)"() {
    const unconfined = { confined: false, reason: "bwrap is not installed", refused: false };
    let shell = unconfined;
    const env = boot({ store: { "xlr-open": "A" }, routes: [
      [isGet("/v1/sessions/A"), () => session("A", false, { tools: "shell", cwd: "/w" })],
      [isGet("/v1/sessions/A/state"), () => json(200, stateOf({ tools: "shell", cwd: "/w", shell }))],
      [isPatch("/v1/sessions/A"), () => json(200, stateOf({ tools: "read", cwd: "/w", shell: null }))],
    ] });
    await tick();
    const note = env.get("shell-note");
    assert.strictEqual(note.hidden, false);
    assert.ok(note.textContent.includes("without an OS sandbox") &&
              note.textContent.includes("bwrap is not installed"), note.textContent);
    // A profile without run_shell: the PATCH reply is the state, and says null.
    env.get("tools").value = "read";
    await env.get("tools-form").fire("submit");
    assert.strictEqual(note.hidden, true);
    assert.strictEqual(note.textContent, "");
    // Refused (sandbox = "bwrap" without one) is not "runs unconfined".
    shell = { confined: false, reason: "sandbox = \"bwrap\" but no bwrap", refused: true };
    const again = boot({ store: { "xlr-open": "A" }, routes: [
      [isGet("/v1/sessions/A"), () => session("A", false, { tools: "shell", cwd: "/w" })],
      [isGet("/v1/sessions/A/state"), () => json(200, stateOf({ tools: "shell", shell }))],
    ] });
    await tick();
    assert.ok(again.get("shell-note").textContent.includes("refused"),
              again.get("shell-note").textContent);
  },

  async "a confined shell or a chat session shows no sandbox note"() {
    const env = boot({ store: { "xlr-open": "A" }, routes: [
      [isGet("/v1/sessions/A"), () => session("A", false, { tools: "shell", cwd: "/w" })],
      [isGet("/v1/sessions/A/state"), () => json(200, stateOf({ tools: "shell",
        shell: { confined: true, reason: null, refused: false } }))],
    ] });
    await tick();
    assert.strictEqual(env.get("shell-note").hidden, true);
    const chat = boot({ store: { "xlr-open": "B" }, routes: [
      [isGet("/v1/sessions/B"), () => session("B")],
    ] });
    await tick();
    assert.strictEqual(chat.get("shell-note").hidden, true);
    // A chat session has no run_shell: its state is not even asked for.
    assert.ok(!chat.log.some((r) => r.path.endsWith("/state")));
  },

  async "queue event shows and clears the waiting note; Stop cancels"() {
    const env = boot({ store: { "xlr-open": "A" }, routes: [
      [(p) => p === "/v1/sessions/A", () => session("A", true)],
      [(p, i) => p === "/v1/sessions/A/cancel" && i.method === "POST",
       () => ({ ok: true, status: 204, json: async () => null })],
    ] });
    await tick();
    const notes = () => env.get("messages").children.filter((n) => n.className === "note queue");
    env.streams[0].push(frame("e.1-0", { type: "turn" }) +
                        frame("e.1-1", { type: "queue", ahead: 2 }));
    await tick();
    assert.strictEqual(notes().length, 1);
    assert.strictEqual(notes()[0].textContent, "Waiting for the console (2 ahead)…");
    env.streams[0].push(frame("e.1-2", { type: "queue", ahead: 1 }));
    await tick();
    assert.strictEqual(notes().length, 1);  // updated in place, not a second note
    assert.strictEqual(notes()[0].textContent, "Waiting for the console (1 ahead)…");
    env.streams[0].push(frame("e.1-3", { type: "queue", ahead: 0 }));
    await tick();
    assert.strictEqual(notes().length, 0);
    // Stop while queued: the cancel is sent and the cancelled end removes the note.
    const env2 = boot({ store: { "xlr-open": "A" }, routes: [
      [(p) => p === "/v1/sessions/A", () => session("A", true)],
      [(p, i) => p === "/v1/sessions/A/cancel" && i.method === "POST",
       () => ({ ok: true, status: 204, json: async () => null })],
    ] });
    await tick();
    env2.streams[0].push(frame("e.2-0", { type: "turn" }) +
                         frame("e.2-1", { type: "queue", ahead: 1 }));
    await tick();
    assert.strictEqual(env2.get("stop").hidden, false);
    await env2.get("stop").fire("click");
    assert.strictEqual(sent(env2, "POST").filter((r) => r.path.endsWith("/cancel")).length, 1);
    env2.streams[0].push(frame("e.2-2", { type: "cancelled", message: "cancelled" }));
    await tick();
    const left = env2.get("messages").children.filter((n) => n.className === "note queue");
    assert.strictEqual(left.length, 0);
    assert.ok(env2.get("messages").textContent.includes("Stopped"));
    assert.strictEqual(env2.get("send").disabled, false);
  },

  async "queue_timeout and a full queue are explained"() {
    const env = boot({ store: { "xlr-open": "A" }, routes: [
      [(p) => p === "/v1/sessions/A", () => session("A", true)],
    ] });
    await tick();
    env.streams[0].push(frame("e.1-0", { type: "queue", ahead: 1 }) +
      frame("e.1-1", { type: "error", code: "queue_timeout",
                       message: "Waited 300 s for the console; nothing was sent. Try again." }));
    await tick();
    const text = env.get("messages").textContent;
    assert.ok(text.includes("Waited 300 s") && !text.includes("Error:"), text);
    assert.ok(!text.includes("ahead"), text);
    const full = boot({ store: { "xlr-open": "B" }, routes: [
      [(p) => p === "/v1/sessions/B", () => session("B")],
      [(p) => p === "/v1/sessions/B/messages", () => json(503, { error: { code: "busy",
        message: "busy", busy_session: "A", queue_full: true } })],
    ] });
    await tick();
    full.get("input").value = "hi";
    await full.get("send-form").fire("submit");
    await tick();
    assert.ok(full.get("chat-banner").textContent.includes("The console queue is full"),
              full.get("chat-banner").textContent);
  },

  async "a duplicated tab gets its own client id"() {
    const env = boot({ store: { "xlr-client": "web-copied" }, windowName: "" });
    await tick();
    assert.notStrictEqual(env.storage.get("xlr-client"), "web-copied");
    const same = boot({ store: { "xlr-client": "web-mine" }, windowName: "xlr:web-mine" });
    await tick();
    assert.strictEqual(same.storage.get("xlr-client"), "web-mine");
  },
};

(async () => {
  let failed = 0;
  for (const [name, check] of Object.entries(checks)) {
    try {
      await check();
      console.log("ok   " + name);
    } catch (error) {
      failed += 1;
      console.log("FAIL " + name + "\n     " + String(error.stack || error).split("\n").slice(0, 3).join("\n     "));
    }
  }
  process.exit(failed ? 1 : 0);
})();
