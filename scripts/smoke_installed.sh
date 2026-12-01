#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
#
# Install the built wheel into clean virtual environments and run the real xlr.
#
#   uv build && scripts/smoke_installed.sh dist
#
# Catches packaging regressions (missing package data, a broken entry point, a
# missing dependency) before an upload to PyPI. CI and the release workflow both
# run this file, so they cannot drift.
#
# Dependencies are resolved from PyPI at install time, not from uv.lock: this is
# the user's install path, which is the point.
#
# Needs bash, uv, curl and a python3 with tomllib (3.11 or newer).
set -euo pipefail

say() { printf 'smoke: %s\n' "$*"; }
die() {
  printf 'smoke: FAIL: %s\n' "$*" >&2
  exit 1
}

[ "$#" -eq 1 ] || die "usage: scripts/smoke_installed.sh DIST_DIR"
[ -d "$1" ] || die "$1 is not a directory"
DIST=$(cd "$1" && pwd)
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

# 1. Exactly one wheel.
shopt -s nullglob
wheels=("$DIST"/*.whl)
shopt -u nullglob
[ "${#wheels[@]}" -eq 1 ] || die "expected exactly one wheel in $DIST, found ${#wheels[@]}"
WHEEL=${wheels[0]}
say "wheel ${WHEEL##*/}"

# uv keeps its own cache and Python installs; only xlr gets a new home.
UV_CACHE_DIR=$(uv cache dir)
UV_PYTHON_INSTALL_DIR=$(uv python dir)
export UV_CACHE_DIR UV_PYTHON_INSTALL_DIR

# 2. A home of its own: no real config, sessions or cache, and no console.
if [ -n "${RUNNER_TEMP:-}" ]; then
  T=$(mktemp -d -p "$RUNNER_TEMP")
else
  T=$(mktemp -d)
fi
FAKE_PID=""
cleanup() {
  if [ -n "$FAKE_PID" ]; then
    kill "$FAKE_PID" 2>/dev/null || true
    wait "$FAKE_PID" 2>/dev/null || true
  fi
  if [ -n "$T" ] && [ "$T" != /tmp ] && case "$T" in /tmp/tmp.* | "${RUNNER_TEMP:-/tmp}"/tmp.*) true ;; *) false ;; esac then
    rm -rf -- "$T"
  else
    say "left $T in place"
  fi
}
trap cleanup EXIT

mkdir -p "$T/home" "$T/config" "$T/data" "$T/cache" "$T/state"
export HOME="$T/home" XDG_CONFIG_HOME="$T/config" XDG_DATA_HOME="$T/data"
export XDG_CACHE_HOME="$T/cache" XDG_STATE_HOME="$T/state"
unset XLR_BASE_URL XLR_PROFILE XLR_API_KEY
export XLR_OFFLINE=1 # no models.dev fetch
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
# Plain output to compare: CI makes the terminal library emit colour.
unset FORCE_COLOR
export NO_COLOR=1 TERM=dumb COLUMNS=200
export PYTHONDONTWRITEBYTECODE=1

# Reads stdin, writes it without ANSI escape sequences.
plain() {
  python3 -c 'import re, sys; sys.stdout.write(re.sub(r"\x1b\[[0-9;?]*[ -/]*[@-~]", "", sys.stdin.read()))'
}

# check_doctor EXPECTED_NAMES FAILING_NAME: the JSON list on stdin has exactly
# these check names; all are ok, or only FAILING_NAME is not.
check_doctor() {
  plain | python3 -c '
import json, sys

expected, failing = sys.argv[1].split(","), sys.argv[2]
checks = json.loads(sys.stdin.read())
names = [c["name"] for c in checks]
assert names == expected, f"checks {names}, expected {expected}"
for c in checks:
    assert c["ok"] is (c["name"] != failing), c
' "$1" "$2"
}

free_port() {
  python3 -c 'import socket;s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1])'
}

cd "$T" # the checkout is not on sys.path

# 3. Plain install.
uv venv --quiet --python 3.12 "$T/plain"
uv pip install --quiet --python "$T/plain/bin/python" "$WHEEL"
"$T/plain/bin/python" -c 'import xllama_remote,sys; p=xllama_remote.__file__; assert "/site-packages/" in p, p'
say "ok 3 plain install; xllama_remote imports from site-packages"
XLR="$T/plain/bin/xlr"

# 4. --version is the version in pyproject.toml.
want="xlr $(python3 -c 'import sys, tomllib; print(tomllib.load(open(sys.argv[1], "rb"))["project"]["version"])' "$ROOT/pyproject.toml")"
got=$("$XLR" --version | plain)
[ "$got" = "$want" ] || die "xlr --version printed '$got', expected '$want'"
say "ok 4 $got"

# 5. --help starts the whole app.
# The help text wraps at the terminal width, so compare with the line breaks folded.
"$XLR" --help | plain >"$T/help.txt"
python3 -c 'import sys; sys.exit(sys.argv[1] not in " ".join(sys.stdin.read().split()))' \
  'Independent project, not affiliated with or endorsed by Microsoft.' <"$T/help.txt" ||
  die "xlr --help does not carry the disclaimer"
say "ok 5 xlr --help"

# 6a. doctor passes against the fake xllama (stdlib only, from the checkout).
# The web check is always there: with no [web] config it passes without a request.
PORT=$(free_port)
(cd "$ROOT" && exec python3 -m tests.fakes.xllama --port "$PORT") >"$T/fake.log" 2>&1 &
FAKE_PID=$!
up=0
for _ in $(seq 50); do
  if curl -fsS -o /dev/null "http://127.0.0.1:$PORT/health" 2>/dev/null; then
    up=1
    break
  fi
  sleep 0.1
done
if [ "$up" -ne 1 ]; then
  cat "$T/fake.log" >&2
  die "the fake xllama did not start on 127.0.0.1:$PORT"
fi
rc=0
XLR_BASE_URL="http://127.0.0.1:$PORT/v1" "$XLR" --no-daemon doctor --json >"$T/doctor-ok.json" || rc=$?
cat "$T/doctor-ok.json"
[ "$rc" -eq 0 ] || die "xlr doctor against the fake exited $rc, expected 0"
check_doctor config,sandbox,web,tcp,health,models,chat "" <"$T/doctor-ok.json"
say "ok 6a doctor passes against the fake: config, sandbox, web, tcp, health, models, chat"
kill "$FAKE_PID" 2>/dev/null || true
wait "$FAKE_PID" 2>/dev/null || true
FAKE_PID=""

# 6b. doctor fails without a console: nothing listens on this port.
CLOSED=$(free_port)
rc=0
XLR_BASE_URL="http://127.0.0.1:$CLOSED/v1" "$XLR" --no-daemon doctor --json >"$T/doctor-closed.json" || rc=$?
cat "$T/doctor-closed.json"
[ "$rc" -eq 1 ] || die "xlr doctor against a closed port exited $rc, expected 1"
check_doctor config,sandbox,web,tcp tcp <"$T/doctor-closed.json"
say "ok 6b doctor fails against a closed port: exit 1, tcp not ok"

# 7. Install with the extras: the daemon starts its CLI and ships the web client.
uv venv --quiet --python 3.12 "$T/extras"
uv pip install --quiet --python "$T/extras/bin/python" "${WHEEL}[daemon,mcp,web]"
"$T/extras/bin/xlr" daemon start --help >/dev/null
"$T/extras/bin/python" -c 'from importlib import resources; assert resources.files("xllama_remote.daemon").joinpath("static","index.html").is_file()' ||
  die "the wheel does not ship the web client (xllama_remote/daemon/static/index.html)"
say "ok 7 extras install [daemon,mcp,web]; xlr daemon start --help; static/index.html ships"

say "PASS ${WHEEL##*/}"
