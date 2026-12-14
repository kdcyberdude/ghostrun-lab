"""Native model/agent adapter registry for game-autoresearch campaigns.

Enforces one shared workspace and command surface across all agent backends.
Games opt into adapters declaratively rather than building bespoke agent loops.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple


@dataclass(frozen=True)
class AgentAdapter:
    name: str
    execution_mode: str          # "host-api" | "in-box-cli" | "local-workspace"
    key_env: str
    api_base_kwarg: str
    supports_model_info: bool
    agent_network: Optional[str] # None (offline) or "public" (agent-phase egress only)
    disable_web_search: bool
    summary: str
    instruction: str


ADAPTERS: Dict[str, AgentAdapter] = {
    "terminus-2": AgentAdapter(
        name="terminus-2",
        execution_mode="host-api",
        key_env="OPENROUTER_API_KEY",
        api_base_kwarg="api_base",
        supports_model_info=True,
        agent_network=None,
        disable_web_search=False,
        summary="Sandboxed terminal researcher; model calls stay on the host with zero credentials in the box.",
        instruction=(
            "## Terminal limits\n"
            "Output is bounded to ~10,000 bytes per turn (middle truncated). Read large files in chunks, "
            "bound logs with `--tail N`, and send `C-c` alone as the final keystroke to interrupt."
        ),
    ),
    "claude-code": AgentAdapter(
        name="claude-code",
        execution_mode="in-box-cli",
        key_env="ANTHROPIC_API_KEY",
        api_base_kwarg="base_url",
        supports_model_info=False,
        agent_network="public",
        disable_web_search=True,
        summary="Claude Code CLI baked into container image; agent-phase API egress only, web search disabled.",
        instruction=(
            "## Shell limits\n"
            "Your shell tool kills long-blocking commands. Never block indefinitely on training waits: "
            "poll status/logs or loop bounded waits (`--timeout 60`)."
        ),
    ),
    "codex": AgentAdapter(
        name="codex",
        execution_mode="in-box-cli",
        key_env="OPENAI_API_KEY",
        api_base_kwarg="base_url",
        supports_model_info=False,
        agent_network="public",
        disable_web_search=True,
        summary="OpenAI Codex CLI agent with bounded shell waits and externalized credentials.",
        instruction=(
            "## Shell & persistence limits\n"
            "Keep shell commands bounded, run `$0` local smoke/ledger checks before launching cloud jobs, "
            "and record every hypothesis and result in `NOTES.md`."
        ),
    ),
    "local-interactive": AgentAdapter(
        name="local-interactive",
        execution_mode="local-workspace",
        key_env="",
        api_base_kwarg="",
        supports_model_info=False,
        agent_network="public",
        disable_web_search=False,
        summary="Interactive coding agent (e.g. Antigravity / IDE agent) running directly in the workspace.",
        instruction=(
            "## Interactive workspace guardrails\n"
            "Run `budget_ledger.py check` before every cloud run, offload multi-hour training to persistent "
            "cloud volumes (never depend on a laptop staying awake), and keep `.game_data/` gitignored."
        ),
    ),
}


def get_adapter(name: Optional[str] = None) -> AgentAdapter:
    key = name or "terminus-2"
    if key not in ADAPTERS:
        raise ValueError(f"Unknown agent adapter {key!r}; expected one of: {', '.join(sorted(ADAPTERS))}")
    return ADAPTERS[key]


def resolve_adapter(allowed: Optional[Iterable[str]], name: Optional[str] = None) -> AgentAdapter:
    allowed_tuple: Tuple[str, ...] = tuple(allowed) if allowed else ("terminus-2",)
    adapter = get_adapter(name)
    if adapter.name not in allowed_tuple:
        raise ValueError(
            f"Adapter {adapter.name!r} is not enabled for this project; allowed: {', '.join(allowed_tuple)}"
        )
    return adapter


def build_cli_kwargs(
    adapter: AgentAdapter,
    *,
    api_base: Optional[str] = None,
    reasoning_effort: Optional[str] = None,
    model_info: Optional[dict] = None,
    extra: Iterable[str] = (),
) -> List[str]:
    kwargs = list(extra)
    if api_base and adapter.api_base_kwarg:
        kwargs.append(f"{adapter.api_base_kwarg}={api_base}")
    if reasoning_effort:
        kwargs.append(f"reasoning_effort={reasoning_effort}")
    if model_info and adapter.supports_model_info:
        kwargs.append("model_info=" + json.dumps(model_info))
    if adapter.disable_web_search:
        kwargs.append("disable_web_search=true")
    return kwargs
