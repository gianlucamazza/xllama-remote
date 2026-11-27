// SPDX-License-Identifier: MIT
// Behaviour checks of the web client (#46/#47), run by tests/daemon/test_web.py.
"use strict";
const assert = require("assert");
const { makeEnv, json, sse, frame, tick } = require("./harness.js");
const APP = process.argv[2];
const TOKEN = "t".repeat(43);

function session(id, running = false) {
  return json(200, { id, title: id, tools: "none", cwd: null, messages: [],
                     turn: running ? { number: 1, running: true } : null });
}

function boot(opts = {}) {
  const env = makeEnv({ "xlr-token": TOKEN, ...(opts.store || {}) }, opts.windowName || "");
  env.streams = [];
  env.routes.push([(p) => p === "/v1/sessions", () => json(200, { sessions: [] })]);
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
