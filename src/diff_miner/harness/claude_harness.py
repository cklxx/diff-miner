"""Claude Code SDK Agent Harness driven explicitly by `(base_url, api_key, model)`.

Reuses one shared harness across all N+1 Diff Miner scenarios:
  - Injects `ANTHROPIC_BASE_URL`, `ANTHROPIC_AUTH_TOKEN`, and model overrides strictly via
    `ClaudeAgentOptions.env` (never mutating global process state or leaking secrets to disk).
  - Isolates from arbitrary `~/.claude/settings.json` overrides via `setting_sources=["project"]`
    so Volcengine Ark (`/api/compatible` or `/api/coding`) or any Anthropic-compatible relay works
    deterministically on Linux servers.
  - Supports both:
      1. `mode="agentic"`    — Claude Code agent with Read/Grep/Glob/Bash tools scoped to shared
                               knowledge base, skills, and run artifacts.
      2. `mode="structured"` — Single-turn, no-tool strict JSON attribution for fast low-token runs.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class HarnessError(RuntimeError):
    """Raised when a Claude Code SDK harness invocation fails."""


@dataclass(frozen=True)
class HarnessConfig:
    """Explicit runtime configuration for one Claude Code SDK invocation."""

    base_url: str
    api_key: str
    model: str
    cwd: Path
    add_dirs: tuple[Path, ...] = ()
    mode: str = "structured"  # "structured" | "agentic"
    max_turns: int = 6
    max_budget_usd: float | None = None
    allowed_tools: tuple[str, ...] = ("Read", "Glob", "Grep")
    cli_path: str | None = None

    def build_sdk_env(self) -> dict[str, str]:
        """Build clean environment variables passed into the Claude Code subprocess."""
        base = self.base_url.rstrip("/")
        env: dict[str, str] = {
            "ANTHROPIC_BASE_URL": base,
            "ANTHROPIC_AUTH_TOKEN": self.api_key,
            "ANTHROPIC_API_KEY": self.api_key,
            "ANTHROPIC_MODEL": self.model,
            "ANTHROPIC_DEFAULT_OPUS_MODEL": self.model,
            "ANTHROPIC_DEFAULT_SONNET_MODEL": self.model,
            "ANTHROPIC_DEFAULT_HAIKU_MODEL": self.model,
            "ANTHROPIC_SMALL_FAST_MODEL": self.model,
            "CLAUDE_CODE_SUBAGENT_MODEL": self.model,
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            "CLAUDE_CODE_DISABLE_TERMINAL_TITLE": "1",
            "CLAUDE_CODE_ATTRIBUTION_HEADER": "0",
        }
        # Preserve PATH / HOME / LANG so claude CLI and tools resolve normally on Linux & macOS
        for k in ("PATH", "HOME", "USER", "LANG", "LC_ALL", "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY"):
            if k in os.environ:
                env[k] = os.environ[k]
        return env


@dataclass
class HarnessRunResult:
    """Structured telemetry and parsed output returned by ClaudeCodeHarness."""

    ok: bool
    base_url: str
    model: str
    mode: str
    duration_s: float
    raw_text: str = ""
    parsed: dict[str, Any] = field(default_factory=dict)
    tool_uses: list[dict[str, Any]] = field(default_factory=list)
    num_turns: int = 0
    total_cost_usd: float | None = None
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "base_url": self.base_url,
            "model": self.model,
            "mode": self.mode,
            "duration_s": round(self.duration_s, 3),
            "num_turns": self.num_turns,
            "total_cost_usd": self.total_cost_usd,
            "tool_uses": self.tool_uses,
            "parsed": self.parsed,
            "raw_text_preview": self.raw_text[:2000],
            "error": self.error,
        }


_FENCE_ALL = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")
_SMART_QUOTE_TRANS = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'"})


def extract_json_object(text: str) -> dict[str, Any]:
    """Extract the final JSON object from an LLM response (fenced or raw)."""
    s = (text or "").strip()
    if not s:
        raise HarnessError("Harness returned empty text")

    candidates: list[str] = []
    fences = _FENCE_ALL.findall(s)
    if fences:
        candidates.append(fences[-1])
    candidates.append(s)

    # Also locate outermost {...} if model prefixed or suffixed commentary
    first_brace = s.find("{")
    last_brace = s.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidates.append(s[first_brace : last_brace + 1])

    last_err: Exception | None = None
    for blob in candidates:
        for variant in (blob, _TRAILING_COMMA_RE.sub(r"\1", blob.translate(_SMART_QUOTE_TRANS))):
            try:
                obj = json.loads(variant)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError as e:
                last_err = e
    raise HarnessError(f"Failed to parse JSON from harness output: {last_err}; preview={s[:240]!r}")


def _collect_sdk_messages(chunks: list[Any]) -> tuple[str, list[dict[str, Any]], int, float | None]:
    """Extract final assistant text, tool call trace, turn count, and cost from SDK messages."""
    texts: list[str] = []
    tool_uses: list[dict[str, Any]] = []
    num_turns = 0
    total_cost: float | None = None

    for msg in chunks:
        cls_name = type(msg).__name__
        if cls_name == "ResultMessage":
            res_text = getattr(msg, "result", None)
            if isinstance(res_text, str) and res_text.strip():
                texts.append(res_text)
            nt = getattr(msg, "num_turns", None)
            if isinstance(nt, int):
                num_turns = nt
            cost = getattr(msg, "total_cost_usd", None)
            if isinstance(cost, (int, float)):
                total_cost = float(cost)
            continue

        content = getattr(msg, "content", None)
        if isinstance(content, list):
            for block in content:
                btype = type(block).__name__
                if btype == "ToolUseBlock":
                    tool_uses.append(
                        {
                            "name": getattr(block, "name", ""),
                            "input_keys": sorted((getattr(block, "input", None) or {}).keys()),
                        }
                    )
                else:
                    t = getattr(block, "text", None)
                    if isinstance(t, str) and t.strip():
                        texts.append(t)
        elif isinstance(getattr(msg, "text", None), str):
            texts.append(msg.text)

    final_text = texts[-1] if texts else ""
    return final_text, tool_uses, num_turns, total_cost


class ClaudeCodeHarness:
    """Reusable Claude Code SDK runner configured by `(base_url, api_key, model)`."""

    def __init__(self, config: HarnessConfig) -> None:
        self.config = config

    def _build_options(self, *, system_prompt: str, expect_json: bool = True) -> Any:
        try:
            from claude_agent_sdk import ClaudeAgentOptions
        except ImportError as exc:
            raise HarnessError(
                "claude-agent-sdk is not installed. Run `uv pip install claude-agent-sdk`."
            ) from exc

        if not self.config.base_url:
            raise HarnessError("Harness base_url is empty")
        if not self.config.api_key:
            raise HarnessError("Harness api_key is empty; set DIFF_MINER_API_KEY or VOLC_ARK_API_KEY")

        opts: dict[str, Any] = {
            "system_prompt": system_prompt,
            "model": self.config.model,
            "cwd": str(self.config.cwd),
            "env": self.config.build_sdk_env(),
            "permission_mode": "bypassPermissions",
        }
        if self.config.cli_path:
            opts["cli_path"] = self.config.cli_path
        if self.config.add_dirs:
            opts["add_dirs"] = [str(p) for p in self.config.add_dirs if p.exists()]
        if self.config.max_budget_usd is not None:
            opts["max_budget_usd"] = self.config.max_budget_usd

        if self.config.mode == "structured":
            opts["max_turns"] = 2
            opts["tools"] = []
            opts["allowed_tools"] = []
            opts["setting_sources"] = []
        else:
            opts["max_turns"] = max(8, self.config.max_turns)
            opts["tools"] = list(self.config.allowed_tools)
            opts["allowed_tools"] = list(self.config.allowed_tools)
            opts["setting_sources"] = ["project"]

        return ClaudeAgentOptions(**opts)

    async def run_prompt(
        self,
        *,
        prompt: str,
        system_prompt: str,
        expect_json: bool = True,
    ) -> HarnessRunResult:
        """Execute one Claude Code SDK `query()` run and collect telemetry + parsed JSON."""
        try:
            from claude_agent_sdk import query
        except ImportError as exc:
            raise HarnessError(
                "claude-agent-sdk is not installed. Run `uv pip install claude-agent-sdk`."
            ) from exc

        options = self._build_options(system_prompt=system_prompt, expect_json=expect_json)
        t0 = time.monotonic()
        chunks: list[Any] = []
        try:
            async for msg in query(prompt=prompt, options=options):
                chunks.append(msg)
        except Exception as exc:
            elapsed = time.monotonic() - t0
            last_res = next(
                (c for c in reversed(chunks) if type(c).__name__ == "ResultMessage"),
                None,
            )
            detail = ""
            if last_res is not None:
                status = getattr(last_res, "api_error_status", None)
                body = (getattr(last_res, "result", "") or "")[:400]
                detail = f" [api_status={status}] {body}" if status else f" {body}"
            return HarnessRunResult(
                ok=False,
                base_url=self.config.base_url,
                model=self.config.model,
                mode=self.config.mode,
                duration_s=elapsed,
                error=f"{exc}{detail}".strip(),
            )

        elapsed = time.monotonic() - t0
        raw_text, tool_uses, num_turns, total_cost = _collect_sdk_messages(chunks)
        parsed: dict[str, Any] = {}
        err = ""
        ok = True
        if expect_json:
            try:
                parsed = extract_json_object(raw_text)
            except HarnessError as exc:
                ok = False
                err = str(exc)

        return HarnessRunResult(
            ok=ok,
            base_url=self.config.base_url,
            model=self.config.model,
            mode=self.config.mode,
            duration_s=elapsed,
            raw_text=raw_text,
            parsed=parsed,
            tool_uses=tool_uses,
            num_turns=num_turns,
            total_cost_usd=total_cost,
            error=err,
        )

    async def ping(self) -> HarnessRunResult:
        """Minimal live smoke test proving Claude Code SDK -> base_url + api_key + model works."""
        return await self.run_prompt(
            system_prompt=(
                "You are a connectivity test endpoint. Reply with ONLY valid JSON: "
                '{"status": "ok", "pong": true}. Do not call tools or add commentary.'
            ),
            prompt='Return {"status": "ok", "pong": true}',
            expect_json=True,
        )
