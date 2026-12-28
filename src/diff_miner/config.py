"""Configuration loader for Diff Miner.

Supports explicit env vars, optional YAML config, and auto-discovery of local Volcengine Ark
credentials (never hardcoded in source control).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

DEFAULT_ARK_COMPATIBLE_URL = "https://ark.cn-beijing.volces.com/api/compatible"
DEFAULT_ARK_CODING_URL = "https://ark.cn-beijing.volces.com/api/coding"
DEFAULT_ARK_MODEL = "deepseek-v4-1-flash-261214"


@dataclass
class HarnessProfile:
    """An Anthropic-compatible endpoint profile usable by Claude Code SDK."""

    name: str
    base_url: str
    model: str
    api_key: str = ""
    description: str = ""

    def masked_dict(self) -> dict[str, Any]:
        key_preview = ""
        if self.api_key:
            key_preview = f"{self.api_key[:6]}...({len(self.api_key)} chars)"
        return {
            "name": self.name,
            "base_url": self.base_url,
            "model": self.model,
            "has_api_key": bool(self.api_key),
            "api_key_preview": key_preview,
            "description": self.description,
        }


@dataclass
class AppConfig:
    """Resolved runtime paths and default harness / validator / comms settings."""

    root_dir: Path
    data_dir: Path
    db_path: Path
    runs_dir: Path
    knowledge_dir: Path
    skills_dir: Path
    tasks_dir: Path | None = None
    metaops_path: Path | None = None
    sim_evaluator_path: Path | None = None
    work_venv: Path | None = None
    trace_file: Path | None = None
    default_profile: HarnessProfile = field(
        default_factory=lambda: HarnessProfile(
            name="volcengine-ark",
            base_url=DEFAULT_ARK_COMPATIBLE_URL,
            model=DEFAULT_ARK_MODEL,
            api_key="",
            description="Volcengine Ark Anthropic-compatible endpoint",
        )
    )
    profiles: dict[str, HarnessProfile] = field(default_factory=dict)
    host: str = "0.0.0.0"
    port: int = 8766


def _find_repo_root() -> Path:
    env_root = os.environ.get("DIFF_MINER_HOME")
    if env_root:
        return Path(env_root).expanduser().resolve()
    cwd = Path.cwd()
    for cand in (cwd, *cwd.parents):
        if (cand / "pyproject.toml").is_file() and (cand / "knowledge").is_dir():
            return cand
    pkg_root = Path(__file__).resolve().parents[2]
    if (pkg_root / "knowledge").is_dir():
        return pkg_root
    return cwd


def _discover_volcengine_keys() -> dict[str, tuple[str, str, str]]:
    """Best-effort discovery of existing Volcengine Ark keys from local proxy config (read-only).

    Never inspects or uses Agent Plan (ark-plan-proxy / /api/plan); strictly selects direct
    Volcengine Ark `/api/compatible` or `/api/coding` credentials when env vars are unset.
    """
    found: dict[str, tuple[str, str, str]] = {}
    proxy_cfg = Path.home() / ".config" / "stand-in-proxy" / "config.json"
    if proxy_cfg.is_file():
        try:
            raw = json.loads(proxy_cfg.read_text(encoding="utf-8"))
            for u in raw.get("upstreams", []):
                base = str(u.get("base_url", "")).rstrip("/")
                key = str(u.get("api_key", "")).strip()
                model = str(u.get("model", "")).strip()
                name = str(u.get("name", "")).strip()
                if not key or "ark.cn-beijing.volces.com" not in base or "/api/plan" in base:
                    continue
                if name:
                    found[name] = (base, key, model)
        except Exception:
            pass
    return found


def _detect_sibling_repo(env_key: str, names: tuple[str, ...]) -> Path | None:
    explicit = os.environ.get(env_key)
    if explicit:
        p = Path(explicit).expanduser().resolve()
        if p.exists():
            return p
    search_roots = [
        Path.cwd().parent,
        Path.home() / "work",
        Path.home() / "code",
        Path.home() / "code" / "cklxx",
        Path.home() / ".gemini" / "antigravity-cli" / "scratch",
    ]
    for root in search_roots:
        for name in names:
            cand = root / name
            if cand.is_dir():
                return cand.resolve()
    return None


def _detect_work_venv(root: Path) -> Path | None:
    explicit = os.environ.get("DIFF_MINER_WORK_VENV")
    if explicit:
        p = Path(explicit).expanduser().resolve()
        if (p / "bin" / "python").is_file():
            return p
    for cand in (
        root.parent / ".venv",
        Path.home() / "work" / ".venv",
    ):
        if (cand / "bin" / "ckpt-sim").is_file() or (cand / "bin" / "metaops").is_file():
            return cand.resolve()
    return None


def _detect_trace_file(root: Path) -> Path | None:
    explicit = os.environ.get("DIFF_MINER_TRACE_FILE")
    if explicit:
        p = Path(explicit).expanduser().resolve()
        if p.is_file():
            return p
    for cand in (
        root.parent / "cc_traces_weka_sample.jsonl",
        Path.home() / "work" / "cc_traces_weka_sample.jsonl",
    ):
        if cand.is_file():
            return cand.resolve()
    return None


def load_config(config_file: str | Path | None = None) -> AppConfig:
    """Load AppConfig from YAML (optional) + environment variables + local Ark discovery."""
    root = _find_repo_root()
    cfg_path = Path(config_file) if config_file else root / "config.yaml"
    yaml_data: dict[str, Any] = {}
    if cfg_path.is_file():
        yaml_data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}

    data_dir = Path(
        os.environ.get("DIFF_MINER_DATA_DIR") or yaml_data.get("data_dir") or (root / "data")
    ).expanduser()
    if not data_dir.is_absolute():
        data_dir = (root / data_dir).resolve()
    db_path = Path(
        os.environ.get("DIFF_MINER_DB_PATH") or yaml_data.get("db_path") or (data_dir / "diff_miner.db")
    ).expanduser()
    if not db_path.is_absolute():
        db_path = (root / db_path).resolve()

    runs_dir = data_dir / "runs"
    knowledge_dir = root / "knowledge"
    skills_dir = root / "skills"
    tasks_dir = root / "tasks"

    discovered = _discover_volcengine_keys()
    profiles: dict[str, HarnessProfile] = {}

    # Seed discovered Volcengine Ark profiles (direct compatible & coding)
    for name, (base, key, model) in discovered.items():
        profiles[name] = HarnessProfile(
            name=name,
            base_url=base,
            model=model,
            api_key=key,
            description=f"Volcengine Ark ({base.rsplit('/', 1)[-1]})",
        )

    # Load user-defined YAML profiles (may reference ${ENV_VAR})
    for pname, pval in (yaml_data.get("harness", {}).get("profiles") or {}).items():
        if not isinstance(pval, dict):
            continue
        raw_key = str(pval.get("api_key", ""))
        if raw_key.startswith("${") and raw_key.endswith("}"):
            raw_key = os.environ.get(raw_key[2:-1], "")
        profiles[pname] = HarnessProfile(
            name=pname,
            base_url=str(pval.get("base_url", DEFAULT_ARK_COMPATIBLE_URL)).rstrip("/"),
            model=str(pval.get("model", DEFAULT_ARK_MODEL)),
            api_key=raw_key,
            description=str(pval.get("description", "")),
        )

    # Resolve primary active profile from env vars > YAML > discovered Volcengine Ark
    env_base = (
        os.environ.get("DIFF_MINER_BASE_URL")
        or os.environ.get("VOLC_ARK_BASE_URL")
        or os.environ.get("ANTHROPIC_BASE_URL")
        or ""
    ).strip().rstrip("/")
    env_key = (
        os.environ.get("DIFF_MINER_API_KEY")
        or os.environ.get("VOLC_ARK_API_KEY")
        or os.environ.get("ANTHROPIC_AUTH_TOKEN")
        or os.environ.get("ANTHROPIC_API_KEY")
        or ""
    ).strip()
    env_model = (
        os.environ.get("DIFF_MINER_MODEL")
        or os.environ.get("VOLC_ARK_MODEL")
        or os.environ.get("ANTHROPIC_MODEL")
        or ""
    ).strip()

    preferred_discovered = (
        profiles.get("ark-direct-dsflash")
        or profiles.get("ark-coding-dsflash")
        or profiles.get("ark-direct-coze")
        or profiles.get("ark-coding-coze")
    )

    active_base = (
        env_base
        or str(yaml_data.get("harness", {}).get("base_url", "")).strip().rstrip("/")
        or (preferred_discovered.base_url if preferred_discovered else DEFAULT_ARK_COMPATIBLE_URL)
    )
    active_key = env_key or (preferred_discovered.api_key if preferred_discovered else "")
    active_model = (
        env_model
        or str(yaml_data.get("harness", {}).get("model", "")).strip()
        or (preferred_discovered.model if preferred_discovered else DEFAULT_ARK_MODEL)
    )

    default_profile = HarnessProfile(
        name="active",
        base_url=active_base,
        model=active_model,
        api_key=active_key,
        description="Active Claude Code SDK Harness target (Volcengine Ark)",
    )
    profiles.setdefault("active", default_profile)

    return AppConfig(
        root_dir=root,
        data_dir=data_dir,
        db_path=db_path,
        runs_dir=runs_dir,
        knowledge_dir=knowledge_dir,
        skills_dir=skills_dir,
        tasks_dir=tasks_dir,
        metaops_path=_detect_sibling_repo("DIFF_MINER_METAOPS_PATH", ("metaops", "MetaOps")),
        sim_evaluator_path=_detect_sibling_repo("DIFF_MINER_SIM_EVALUATOR_PATH", ("sim_evaluator",)),
        work_venv=_detect_work_venv(root),
        trace_file=_detect_trace_file(root),
        default_profile=default_profile,
        profiles=profiles,
        host=os.environ.get("DIFF_MINER_HOST", str(yaml_data.get("host", "0.0.0.0"))),
        port=int(os.environ.get("DIFF_MINER_PORT", str(yaml_data.get("port", 8766)))),
    )
