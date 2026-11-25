# Security

The xllama LAN API is **plain HTTP with no authentication**, to be used only on a **trusted LAN** or through a **private tunnel**. Anyone who can reach the port can list models, run completions, and (on later API routes) pull catalogue models or start image generation. Treat the endpoint as a console sitting on your desk, not as a server on the internet.

## Trusted LAN only

Enable **Settings → LAN API** only on a network you trust. Keep xllama in the foreground while the listener is on. The endpoint is opt-in and default off; it dies when the app leaves the foreground.

`xlr` does not add a password, TLS, or an API key. The API has none, and this client does not fake them.

## Off-LAN

If you need a laptop that is not on the same LAN, use a **private tunnel**:

- Tailscale (or similar overlay) to the machine or console network
- SSH port-forward to a host that *is* on the LAN

Point `xlr` at the tunnel’s local URL. Still do not publish that port.

## Never

- Do not port-forward the console API to `0.0.0.0` on a public VPS
- Do not put the console IP in a public gist, screenshot, or this repo
- Do not log prompts, completions, or base URLs to a third-party service from this client
- Do not send `Authorization` headers that might leak into traces; the API ignores them and they help nobody

## Reporting

This repo is private. Report security issues to the maintainer: Gianluca Mazza (GitHub `@gianlucamazza`).
