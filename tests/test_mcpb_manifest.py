"""The MCPB manifest must match the server it describes.

Claude Desktop shows ``manifest.json``'s tool list before installing, and the
directory review compares it with what ``tools/list`` returns. These checks are
offline: they read the manifest and the registered tools, nothing else.
"""

from __future__ import annotations

import asyncio
import json
import pathlib
import re

from dashai_mcp import __version__
from dashai_mcp.server import mcp

RAIZ = pathlib.Path(__file__).resolve().parent.parent
MANIFEST = json.loads((RAIZ / "manifest.json").read_text(encoding="utf-8"))


def _tools():
    return asyncio.run(mcp.list_tools())


def test_version_matches_package():
    assert MANIFEST["version"] == __version__
    pyproject = (RAIZ / "pyproject.toml").read_text(encoding="utf-8")
    assert re.search(rf'^version = "{re.escape(__version__)}"$', pyproject, re.M)


def test_manifest_tools_match_server_tools():
    declared = {t["name"] for t in MANIFEST["tools"]}
    registered = {t.name for t in _tools()}
    assert declared == registered


def test_every_tool_has_full_annotations():
    for tool in _tools():
        a = tool.annotations
        assert a is not None, tool.name
        assert a.title, tool.name
        assert a.read_only_hint is not None, tool.name
        assert a.destructive_hint is not None, tool.name
        assert a.idempotent_hint is not None, tool.name
        assert a.open_world_hint is not None, tool.name


def test_no_tool_is_destructive_and_writers_are_marked():
    writers = {"dashai_train_model", "dashai_predict"}
    for tool in _tools():
        assert tool.annotations.destructive_hint is False, tool.name
        assert tool.annotations.read_only_hint is (tool.name not in writers), tool.name


def test_tool_names_are_short_and_safe():
    for tool in _tools():
        assert len(tool.name) <= 64, tool.name
        assert re.fullmatch(r"[a-z0-9_]+", tool.name), tool.name


def test_manifest_points_at_files_that_exist():
    assert (RAIZ / MANIFEST["icon"]).is_file()
    assert (RAIZ / MANIFEST["server"]["entry_point"]).is_file()
    assert (RAIZ / "PRIVACY.md").is_file()
    assert any(p.endswith("/PRIVACY.md") for p in MANIFEST["privacy_policies"])


# ── Claude plugin (plugin/) ─────────────────────────────────────────────────
# The directory accepts local servers only inside a plugin. The plugin runs the
# published PyPI release, pinned by plugin/uv.lock, so its pin has to move with
# every release.

PLUGIN = RAIZ / "plugin"


def test_plugin_pins_this_release():
    plugin = json.loads((PLUGIN / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
    assert plugin["version"] == __version__
    pyproject = (PLUGIN / "pyproject.toml").read_text(encoding="utf-8")
    assert f'"dashai-mcp=={__version__}"' in pyproject
    lock = (PLUGIN / "uv.lock").read_text(encoding="utf-8")
    assert re.search(rf'name = "dashai-mcp"\nversion = "{re.escape(__version__)}"', lock)


def test_plugin_follows_directory_python_rules():
    pyproject = (PLUGIN / "pyproject.toml").read_text(encoding="utf-8")
    assert "[build-system]" not in pyproject and "[tool" not in pyproject
    assert "dynamic" not in pyproject
    server = json.loads((PLUGIN / ".mcp.json").read_text(encoding="utf-8"))["mcpServers"]["dashai"]
    assert server["command"] == "uv"
    assert server["args"] == [
        "run",
        "--directory", "${CLAUDE_PLUGIN_ROOT}",
        "--project", "${CLAUDE_PLUGIN_ROOT}",
        "--frozen", "--isolated", "--no-dev", "--no-build", "--no-config", "--no-python-downloads",
        "${CLAUDE_PLUGIN_ROOT}/server.py",
    ]
    assert not any(k == "PATH" or k.startswith(("UV_", "PYTHON", "NODE_")) for k in server.get("env", {}))
    for f in PLUGIN.rglob("*"):
        if f.is_file() and f.suffix not in {".png"}:
            assert f.stat().st_size < 256 * 1024, f
