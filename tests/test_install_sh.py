"""sidecar/install.sh against a temporary HOME with launchctl, uv and pgrep stubbed (nothing is installed or
loaded). The script and its inputs are copied to a temp dir with a tiny fake model cache, so no real model
cache is ever copied."""
from __future__ import annotations

import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

from conftest import ROOT

SIDECAR = ROOT / "sidecar"
ZSH = shutil.which("zsh")
pytestmark = pytest.mark.skipif(ZSH is None, reason="install.sh is a zsh script")

STUB_LAUNCHCTL = """#!/bin/sh
echo "launchctl $*" >> "$CALLS"
exit 0
"""
# uv venv creates a fake venv whose python answers the ping heredoc; uv pip records its args.
STUB_UV = """#!/bin/sh
echo "uv $*" >> "$CALLS"
if [ "$1" = "venv" ]; then
  for last; do :; done
  mkdir -p "$last/bin"
  printf '#!/bin/sh\\ncat >/dev/null\\necho "{ok: True}"\\nexit 0\\n' > "$last/bin/python"
  chmod +x "$last/bin/python"
fi
exit 0
"""
STUB_PGREP = """#!/bin/sh
echo "pgrep $*" >> "$CALLS"
exit 1
"""
STUB_PLUTIL = """#!/bin/sh
echo "plutil $*" >> "$CALLS"
exit 0
"""


def _exe(p: Path, body: str) -> None:
    p.write_text(body)
    p.chmod(p.stat().st_mode | stat.S_IXUSR)


@pytest.fixture
def env(tmp_path):
    here = tmp_path / "sidecar"
    here.mkdir()
    for f in ("install.sh", "ai.sarathi.embed.plist.template", "requirements.lock"):
        shutil.copy(SIDECAR / f, here / f)
    shutil.copytree(SIDECAR / "sarathi_embed", here / "sarathi_embed",
                    ignore=shutil.ignore_patterns("__pycache__"))
    (here / "models").mkdir()
    (here / "models" / "fake.bin").write_text("m")
    (here / "install.sh").chmod(0o755)
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    _exe(bin_ / "launchctl", STUB_LAUNCHCTL)
    _exe(bin_ / "uv", STUB_UV)
    _exe(bin_ / "pgrep", STUB_PGREP)
    if not Path("/usr/bin/plutil").exists():
        _exe(bin_ / "plutil", STUB_PLUTIL)  # real plutil -lint is used on macOS
    home = tmp_path / "home"
    (home / "Library" / "LaunchAgents").mkdir(parents=True)
    calls = tmp_path / "calls.log"
    e = {"HOME": str(home), "PATH": f"{bin_}:/usr/bin:/bin:/usr/sbin:/sbin", "UV": str(bin_ / "uv"),
         "CALLS": str(calls), "LANG": "C"}
    return {"here": here, "home": home, "calls": calls, "env": e}


def run(env, *args):
    return subprocess.run([ZSH, "-f", str(env["here"] / "install.sh"), *args], env=env["env"],
                          capture_output=True, text=True, timeout=60)


def calls(env) -> list[str]:
    return env["calls"].read_text().splitlines() if env["calls"].exists() else []


def test_install_twice_idempotent_and_ordered(env):
    for i in range(2):
        r = run(env)
        assert r.returncode == 0, r.stdout + r.stderr  # pgrep finding nothing must not fail the script
        assert "sarathi-embed is up" in r.stdout
    c = [x for x in calls(env) if x.startswith(("launchctl ", "uv "))]
    assert sum(x.startswith("pgrep ") for x in calls(env)) == 2
    # every run: bootout first (before the venv is replaced), then uv venv --clear, then bootstrap
    runs = [c[i:i + 4] for i in range(0, len(c), 4)]
    assert len(runs) == 2, c
    for seq in runs:
        assert seq[0].startswith("launchctl bootout gui/")
        assert seq[1].startswith("uv venv --clear --python 3.12 ")
        assert seq[2].startswith("uv pip install ") and "--require-hashes" in seq[2]
        assert seq[3].startswith("launchctl bootstrap gui/")
    dest = env["home"] / ".hermes" / "tools" / "sarathi-embed"
    assert (dest / "models" / "fake.bin").exists() and (dest / "sarathi_embed" / "server.py").exists()
    run_dir = env["home"] / ".hermes" / "run"
    assert stat.S_IMODE(os.stat(run_dir).st_mode) == 0o700
    plist = (env["home"] / "Library" / "LaunchAgents" / "ai.sarathi.embed.plist").read_text()
    assert "@HOME@" not in plist and "@MODEL@" not in plist
    assert f"<string>{env['home']}/.hermes/run/sarathi-embed.sock</string>" in plist
    assert "<string>BAAI/bge-small-en-v1.5</string>" in plist


def test_supported_alternative_model_rendered(env):
    r = run(env, "--model", "intfloat/multilingual-e5-small")
    assert r.returncode == 0, r.stderr
    plist = (env["home"] / "Library" / "LaunchAgents" / "ai.sarathi.embed.plist").read_text()
    assert "<string>intfloat/multilingual-e5-small</string>" in plist


@pytest.mark.parametrize("model", ["evil|x", "a/b</string><string>--x", "a&b/c", "../x", "noslash", "a/b c",
                                   "a/b\n", ""])
def test_bad_model_rejected_before_anything(env, model):
    r = run(env, "--model", model)
    assert r.returncode == 2 and "bad --model" in r.stderr
    assert calls(env) == []  # no launchctl, no uv
    assert not (env["home"] / ".hermes").exists()
    assert not (env["home"] / "Library" / "LaunchAgents" / "ai.sarathi.embed.plist").exists()


def test_unknown_arg_rejected(env):
    r = run(env, "--nope")
    assert r.returncode == 2 and calls(env) == []
