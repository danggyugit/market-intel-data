"""Claude Code in headless mode (``claude -p``) on the always-on MacBook.

No API key: the CLI uses the Mac's Claude login (keychain) or the long-lived
token from ``claude setup-token`` (``CLAUDE_CODE_OAUTH_TOKEN``, loaded by
``scripts/run_daily.sh`` from ``~/.config/market-intel/env``).

Safety: input text (headlines) is untrusted, so the model runs with **no
tools**, no MCP servers and no session saved, from an empty temp directory.
It can only return text, which must match the given JSON schema.

Disable with ``MI_LLM=0``. Model: ``MI_LLM_MODEL`` (default ``sonnet``).
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import tempfile

logger = logging.getLogger(__name__)


def available() -> bool:
    return os.environ.get("MI_LLM", "1") != "0" and _binary() is not None


def _binary() -> str | None:
    return os.environ.get("MI_CLAUDE_BIN") or shutil.which("claude")


def model_name() -> str:
    return os.environ.get("MI_LLM_MODEL", "sonnet")


def run_json(prompt: str, schema: dict, system: str, timeout: int = 600) -> dict:
    """Run one headless request; return the schema-validated object.

    Raises RuntimeError on any failure (missing CLI, auth, timeout, bad output).
    """
    binary = _binary()
    if os.environ.get("MI_LLM", "1") == "0" or binary is None:
        raise RuntimeError("claude CLI not available (or MI_LLM=0)")
    cmd = [
        binary, "-p",
        "--output-format", "json",
        "--tools", "",
        "--strict-mcp-config",
        "--no-session-persistence",
        "--model", model_name(),
        "--system-prompt", system,
        "--json-schema", json.dumps(schema, ensure_ascii=False),
    ]
    with tempfile.TemporaryDirectory(prefix="mi-llm-") as cwd:
        try:
            proc = subprocess.run(cmd, input=prompt, capture_output=True, text=True,
                                  timeout=timeout, cwd=cwd, check=False)
        except subprocess.TimeoutExpired as e:
            raise RuntimeError(f"claude timed out after {timeout}s") from e
    if proc.returncode != 0:
        raise RuntimeError(f"claude exit {proc.returncode}: {(proc.stderr or proc.stdout).strip()[:300]}")
    try:
        out = json.loads(proc.stdout)
    except json.JSONDecodeError as e:
        raise RuntimeError(f"claude returned non-JSON: {proc.stdout[:200]}") from e
    if out.get("is_error"):
        raise RuntimeError(f"claude error: {str(out.get('result'))[:300]}")
    data = out.get("structured_output")
    if data is None:
        try:
            data = json.loads(out.get("result") or "")
        except json.JSONDecodeError as e:
            raise RuntimeError("claude output did not match the schema") from e
    logger.info("claude ok (%s, %.1fs)", model_name(), (out.get("duration_ms") or 0) / 1000)
    return data
