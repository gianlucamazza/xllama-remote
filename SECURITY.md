# Security

The xllama LAN API is **plain HTTP with no authentication**, to be used only on a **trusted LAN** or through a **private tunnel**. Anyone who can reach the port can list models, run completions, pull catalogue models and start image generation. Treat the endpoint as a console sitting on your desk, not as a server on the internet.

## Trusted LAN only

Enable **Settings → LAN API** only on a network you trust. Keep xllama in the foreground while the listener is on. The endpoint is opt-in and default off; it dies when the app leaves the foreground.

`xlr` does not add a password, TLS, or an API key. The API has none, and this client does not fake them.

## Tools run on your PC

`xlr run` and the REPL (any `/tools` profile but `none`) execute tool calls that a small model proposes. Treat every proposal as untrusted: text inside a file or a command's output can steer the model. The permission engine, not the prompt, decides what runs:

- tools only in trusted folders (including the home directory when explicitly trusted); reads only inside `--cwd`. Trusting the home covers its ordinary folders, never its hidden entries (`.bashrc`, `.config`, `.kube`, `.docker`…): with the home as `--cwd` they are neither read nor written, and a folder among them needs its own `xlr trust`;
- `list_dir` hides dotfiles unless asked and never lists secret stores (`.ssh`, `.aws`, `.gnupg`, `.env*`, `.netrc`) or xlr's own config; writes and shell commands ask first, and are refused without a terminal;
- `.git`, `.xlr`, `.direnv` and the secret stores (`.ssh`, `.aws`, `.gnupg`, `.env*`, `.netrc`) are never written, and secret stores never read, even with `--yolo`;
- `deny` rules in `[agent]` always win;
- `write_file` and `edit_file` replace a file in one rename (a temporary file in the same folder, flushed first), so an interrupted write leaves the old contents or the new ones in full, and an existing file keeps its permission bits. The path is resolved again just before the temporary file is made and before the rename: one that leads elsewhere since the check (a symlink swapped in, to outside `--cwd` or to a protected entry) is refused and nothing is written;
- on Linux, `run_shell` runs in a bubblewrap sandbox (`[agent] sandbox`, default `auto`). Only system directories (`/usr`, `/etc`, `/opt`, `/var`…) are visible, read-only; home, `/srv`, `/mnt` and other projects are not mounted. `/tmp`, `/var/tmp` and `/run` are empty, so Docker, D-Bus, agent and keyring sockets cannot be reached. `--cwd` is writable, and `sandbox_read` paths are read-only: a `sandbox_read` path that is `/`, your home, contains it or is a secret store is refused when the config loads. Inside `--cwd`, `.git` is read-only and secret stores are unreadable (through symlinks too); secret stores inside `sandbox_read` paths are unreadable as well. Anything else in a `sandbox_read` path is visible to commands and to the model, so list toolchains (`~/.local/share/uv`), not config directories that hold tokens (`~/.config/gh`). There is no network, and the environment is cleared (API keys are not passed). Limits: entries are masked when the command starts, so a file the command creates is not; what it writes in `--cwd` (a `Makefile`, an `.envrc`) is still there for you to run later; a `--cwd` that is `/`, your home or contains it is refused; and so is a `--cwd` with more than 50 000 entries to check (build and dependency folders such as `node_modules`, `.venv`, `target` are skipped), because it is searched before every command. `auto` falls back to running unconfined, with a notice on the turn (TUI, `xlr run`, the web client) and in the session's state (the terminal header says `shell unconfined`, the web client a note), where bubblewrap cannot create a sandbox; `sandbox = "bwrap"` refuses instead. A config with `allow_shell` patterns and `sandbox = "auto"` is refused when it loads where there is no sandbox (and `xlr doctor` fails its sandbox check), because those commands would run both without asking and unconfined; `sandbox = "off"` keeps `allow_shell` as an explicit choice to run them unconfined. `--yolo` does not turn the sandbox off.

MCP servers (`[mcp.servers.*]`, off by default) run with your user's rights, as in any MCP client. xlr starts only enabled ones and passes a stdio server only the variables you name in `env`. A `bearer_token_env` token is sent only over `https://` (plain `http://` only to localhost). Each tool call asks unless the server's `allow` lists it, and `deny` rules (`server.tool`) win. Enable servers you would run yourself.

In fullscreen chat, approving workspace edits with Alt+S applies to eligible file writes in the same folder until the editor closes or the user runs `/tools ask`. Each call still passes through the permission engine. Temporary trust for an attached editor requires a live grant created on the daemon host for that controller, session and folder.

Web tools reach the internet from this machine. They are offered only once `[web]` is configured (then in the `read`, `edit` and `shell` profiles too, unless `in_profiles = false`) or with `-t web` / `all`; the rules below apply in every profile:

- `web_fetch` connects only to public addresses: the name is resolved by xlr, every address must be global (no loopback, RFC 1918, link-local, CGNAT, IPv6 ULA, multicast; IPv4-mapped included), and the request goes to that address with the name in `Host` and TLS SNI, so DNS rebinding cannot redirect it to the console's unauthenticated API or a router. Redirects are re-checked hop by hop, for the address and for the permission rules: a redirect to another host outside `allow_domains` asks (an open redirect on an allowed site cannot carry the URL elsewhere), and `deny` applies to every hop; no cookies, no credentials in URLs, no proxy from the environment.
- A URL runs without asking only if it appeared in the conversation (typed by you, or returned by `web_search`/`web_fetch`; never the model's own text, a `/compact` summary, or other tool results, which echo the model's arguments: `read_file("https://x/?q=<secret>")` answers "… does not exist") and its host is in `[web] allow_domains`. A URL the model builds itself (`https://evil.example/?q=<secret>`) always asks: that is the exfiltration channel when a model has read files and the web.
- Host names are compared lower-case, without a trailing dot and in IDNA form, so `evil.com.` or a Unicode spelling does not dodge a `deny` rule.
- `web_search` queries leave the machine, so each asks unless `allow_search = true`.
- Page text is untrusted: results are marked as information, not instructions, and the permission rules above still apply to every later call. There is no taint tracking: after reading a page, a write or a shell command asks as usual, it is not blocked.
- robots.txt is honoured for URLs the model found (as the MCP reference fetch server does), with the User-Agent `xlr/<version>`.

Use `--yolo` only in a throwaway container or VM.

## The local daemon

`xlr daemon start` (optional `[daemon]` extra) is an HTTP endpoint that runs conversations and tools as you, so it is treated as a **tool-execution surface**: whoever holds its token can make this PC read, write and run commands within your permission rules.

- by default it binds only to loopback (127.0.0.1 or ::1);
- any other address needs `--allow-lan`, an IP address (not a name) and a token that already exists (`xlr daemon token` creates it; the daemon does not create one on the LAN by itself). A public address is refused even then, and so are multicast, reserved, link-local and 6to4/Teredo ones. `100.64.0.0/10` is accepted for Tailscale, but on some ISPs it is the carrier's shared network, not your LAN. On the LAN it prints a warning at start. Use it on a **trusted LAN** only, and reach it from elsewhere only through a **private tunnel** (Tailscale, WireGuard, SSH): never forward its port to the internet;
- `--host 0.0.0.0` (or `::`, every interface; on Linux `::` usually covers IPv4 too) is a footgun: it listens on every network this PC joins, including a public address on a server, Wi-Fi hotspots and container bridges, so the public-address refusal does not apply. It is accepted only with `[daemon] allowed_hosts`. Those names (`pc.local`, a tailnet name) stop a browser being tricked through DNS rebinding; they are not access control, since any program can send any `Host`. The token is the access control. Prefer the one LAN address;
- every request needs `Authorization: Bearer <token>`, on loopback too. The token is created at first start in a `0600` file under the config dir (`xlr daemon token` prints the path, never the token). Tools cannot read that dir, a token file other users can read is refused, the token is never taken from a URL and never logged, and it is compared in constant time. `xlr daemon token --rotate` replaces it, and a running daemon refuses the old one from its next request, without a restart: it checks the file on each request and reads it again when it changed. A token file that cannot be used any more (removed, open to other users, not valid) accepts no token until it is fixed; the daemon logs why, never the token;
- `Host` must name the daemon (on loopback `127.0.0.1:<port>`, `localhost:<port>`, `[::1]:<port>` and nothing else, whatever the config; on the LAN its address and `[daemon] allowed_hosts`, with the port) and a present `Origin` must too, otherwise `403`: a web page or a DNS name rebound to 127.0.0.1 cannot reach it. A request that repeats `Host`, `Origin` or `Authorization` gets `400`. The daemon offers no WebSocket interface: a WebSocket handshake that fails these checks is closed with code `1008` before it is accepted, and one that passes them is closed too, since no route serves WebSockets;
- it runs conversations with the same permission engine as the REPL: tools only in a session's trusted folder (given when the session is created), `deny` rules and protected paths apply, and a tool that needs asking is asked of the client that reads the turn (`approval` event, answered with `POST …/approvals/{id}`). No answer is a deny: after 300 s (`[daemon] approval_timeout_s`), when no client has been connected for 30 s, on cancel or shutdown. Nothing is ever allowed by default, and the daemon never asks on its own terminal. Anyone holding the token can answer when no other client is attached (the attached controller has the session to itself), so keep the token file private;
- the web client at `/` is a thin client: it holds the token in that browser tab only (`sessionStorage`, never in a URL or in `localStorage`), shows model and tool output as text, never as HTML, and is served with a strict Content-Security-Policy (no inline script, `connect-src 'self'`, no framing). Tools still run on this PC, and every one that needs asking waits for a tap on Allow; leaving a session declines what is open, and a closed tab is declined by the daemon after its 30 s grace. Only the page's three static files are served without the token, behind the same Host/Origin checks;
- no TLS, also on the LAN: the token and every prompt and reply cross the network in clear text, so anyone on that network who can watch the traffic can take the token. A tunnel adds the encryption. The daemon protects its own endpoint only: the xllama API it talks to stays plain HTTP without authentication, and the daemon does not change that.

## API keys and network

- API keys are read from the environment variable named by `api_key_env` (or `XLR_API_KEY`), never from `config.toml`, and are sent only as `Authorization: Bearer` to the configured base URL. Redirects are refused.
- A console on the LAN, or a self-hosted `web_search` engine on it, is never reached through a proxy from the environment (`HTTP_PROXY`, `HTTPS_PROXY`, `ALL_PROXY`), so a corporate proxy neither breaks the connection nor receives your prompts or queries. This applies when the URL's host is an address that is not global (for example loopback, RFC 1918, link-local, CGNAT, IPv6 ULA, `0.0.0.0`) or a local name: `localhost`, a single-label name, or one ending in `.localhost`, `.local`, `.lan`, `.home.arpa` or `.internal`. The decision needs no DNS lookup. The environment's CA settings (`SSL_CERT_FILE`, `SSL_CERT_DIR`) still apply, so a private CA on an https LAN backend keeps verifying. A backend on the internet keeps the environment's proxy and `NO_PROXY`. A LAN console behind any other name needs its address, or a `NO_PROXY` entry.
- `xlr discover` scans only when you run it, only RFC 1918 or link-local IPv4 ranges of up to 1024 addresses (default: your network, or the /24 around you if it is larger; refused if it is not one of those; never through a proxy), with a TCP connect and `GET /health` per open port. Nothing is sent beyond that, and nothing scans in the background.
- Model metadata may be fetched from `https://models.dev/api.json` (public, no data sent, cached 24 h). Disable with `XLR_OFFLINE=1` or `[models] database = false`.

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

Please do not open a public issue for a security problem. Report it privately through GitHub's private vulnerability reporting: the **Security** tab of this repository → **Report a vulnerability**. The maintainer is Gianluca Mazza (GitHub `@gianlucamazza`). Do not include console addresses, tokens or prompts you would not want published.
