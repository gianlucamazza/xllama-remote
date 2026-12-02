// SPDX-License-Identifier: MIT
// A minimal fake DOM, storage and fetch to run app.js under node (no browser).
"use strict";
const fs = require("fs");
const vm = require("vm");

class El {
  static focused = null; // the element focus() was last called on
  constructor(tag, id) {
    this.tag = tag; this.id = id; this.children = []; this.parent = null;
    this.className = ""; this._text = ""; this.hidden = false; this.disabled = false;
    this.value = ""; this.listeners = {}; this.attributes = {}; this.scrollTop = 0;
    this.scrollHeight = 0;
  }
  get textContent() { return this._text + this.children.map((c) => c.textContent).join(""); }
  set textContent(v) { this._text = String(v); this.children = []; }
  append(...nodes) { for (const n of nodes) { n.parent = this; this.children.push(n); } }
  remove() {
    if (this.parent) this.parent.children = this.parent.children.filter((c) => c !== this);
    this.parent = null;
  }
  replaceChildren() { this.children = []; }
  setAttribute(k, v) { this.attributes[k] = String(v); }
  get lastElementChild() { return this.children[this.children.length - 1] || null; }
  addEventListener(t, f) { (this.listeners[t] ||= []).push(f); }
  focus() { El.focused = this; }
  async fire(t, ev = {}) {
    const e = { preventDefault() {}, ...ev };
    for (const f of this.listeners[t] || []) await f(e);
  }
  requestSubmit() { return this.fire("submit"); }
  find(pred) {
    if (pred(this)) return this;
    for (const c of this.children) { const hit = c.find(pred); if (hit) return hit; }
    return null;
  }
}

function makeEnv(storeInit = {}, windowName = "") {
  const ids = {};
  const get = (id) => (ids[id] ||= new El("x", id));
  for (const id of ["login", "sessions", "chat", "back", "logout", "chat-banner", "shell-note"]) get(id).hidden = true;
  const main = new El("main");
  const storage = new Map(Object.entries(storeInit));
  const sessionStorage = {
    getItem: (k) => (storage.has(k) ? storage.get(k) : null),
    setItem: (k, v) => storage.set(k, String(v)),
    removeItem: (k) => storage.delete(k),
  };
  const log = [];
  const routes = [];
  async function fetch(path, init = {}) {
    log.push({ path, method: init.method || "GET", headers: init.headers || {}, body: init.body });
    for (const [pred, handler] of routes) if (pred(path, init)) return handler(path, init);
    throw new TypeError("no route " + path);
  }
  const win = { sessionStorage, requestAnimationFrame: (f) => f(), name: windowName };
  const ctx = {
    window: win,
    document: { getElementById: get, createElement: (t) => new El(t), querySelector: () => main },
    crypto: require("crypto").webcrypto,
    fetch, setTimeout, setInterval, clearInterval, TextDecoder, Promise, Date, Math, JSON,
    String, Number, Array, Uint8Array, Map, Set, Error, TypeError, console, AbortController,
  };
  vm.createContext(ctx);
  return {
    ids, get, storage, log, routes, win, focused: () => El.focused,
    run(app) { vm.runInContext(fs.readFileSync(app, "utf8"), ctx); },
  };
}

function json(status, data) {
  return { ok: status >= 200 && status < 300, status, json: async () => data };
}

// A controllable event stream: push(text) / end() / fail(); aborts honoured.
function sse(init) {
  const queue = []; let wake = null;
  const put = (item) => { if (wake) { const w = wake; wake = null; w(item); } else queue.push(item); };
  if (init && init.signal) init.signal.addEventListener("abort", () => put("ABORT"));
  const take = () => new Promise((res) => { if (queue.length) res(queue.shift()); else wake = res; });
  const enc = new TextEncoder();
  return {
    reply: { ok: true, status: 200, body: { getReader: () => ({ read: async () => {
      const item = await take();
      if (item === "END") return { done: true };
      if (item === "FAIL") throw new TypeError("network error");
      if (item === "ABORT") { const e = new Error("aborted"); e.name = "AbortError"; throw e; }
      return { value: enc.encode(item), done: false };
    } }) } },
    push: (t) => put(t), end: () => put("END"), fail: () => put("FAIL"),
  };
}

const frame = (id, ev) => `id: ${id}\nevent: ${ev.type}\ndata: ${JSON.stringify(ev)}\n\n`;
const tick = (ms = 10) => new Promise((r) => setTimeout(r, ms));
module.exports = { makeEnv, json, sse, frame, tick };
