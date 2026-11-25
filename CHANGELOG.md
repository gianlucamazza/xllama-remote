# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Private scaffold for `xlr`, a thin remote CLI for the xllama LAN API.
- Config resolution: `--base-url`, then `XLR_BASE_URL`, then a platformdirs config file.
- `xlr models` (`GET /v1/models`) with `[active]` on the loaded model.
- `xlr chat` (`POST /v1/chat/completions`), including `--stream` SSE until `data: [DONE]`.
- Error mapping for unreachable API, HTTP 503 busy, and HTTP 404 missing model.

### Changed

- `xlr --help` states that the LAN API is plain HTTP with no authentication and is for a trusted LAN or a private tunnel.
- HTTP client does not follow redirects.
- An SSE stream that closes without `data: [DONE]` is an error.
