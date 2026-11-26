# Mission

`xlr` exists so you can use [xllama](https://github.com/gianlucamazza/xllama) on an Xbox Series X|S from a laptop, a phone, or a script, over a trusted network. Independent project, not affiliated with or endorsed by Microsoft.

xllama already exposes an OpenAI-compatible LAN HTTP endpoint. The missing piece is a small, honest client: type a prompt on another machine, get a completion from the console, without standing up a second inference stack.

## Why a separate repo

The console app owns models, sampling, and process lifetime. A remote CLI should not copy that. Putting `xlr` in its own private repository keeps the client thin, lets it version against the published API contract, and avoids colliding with `xllama-cli`, the host-inference binary in the xllama repo.

## Principles

1. **No inference here.** `xlr` does not load GGUF or ONNX weights, does not sample tokens, and does not vendor xllama internals. What it runs locally is the agent side: the model's tool calls, under a permission engine and a sandbox, with your consent. The same client also talks to any OpenAI-compatible server, so the harness can be measured and used beyond the console.
2. **Follow the xllama API contract.** Endpoints, status codes, SSE framing, and version differences come from `docs/api-endpoint.md` in xllama. This client does not invent a parallel protocol.
3. **Safe by default.** No console address is baked into the source. The API has no authentication, so `xlr` never pretends it does. The default posture is “you must point at a URL you control on a trusted network.”
4. **Clear failure.** Connection refused means the app is not in the foreground or the LAN API is off. 503 means the single inference slot is busy. 404 means that model is not on the console.

## What this is not

Not a hosted service. Not a public inbound proxy. Not a replacement for the on-console UI. Not an inference engine. Not an autonomous agent: tools act only in folders you trust, and anything beyond reading asks first.
