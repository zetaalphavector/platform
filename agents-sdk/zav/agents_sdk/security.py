from __future__ import annotations

from typing import Any, Dict, List, Optional, Set

from zav.logging import logger

# Fields that must always be supplied by the service layer / handler itself and
# therefore must not be overridden by user-supplied ``bot_params``.
_PROTECTED_HANDLER_PARAMS: Set[str] = {
    "tenant",
    "request_headers",
    "index_id",
    "session_id",
    "agent_depth",
    "sub_agent_count",
    "sub_agent_approvals",
}

# Spawn limits, tool rules, the agent's prompt, its tool-step cap and whether it
# runs code belong to the agent setup and the tenant: only the setup sets them.
# Otherwise a request, or a delegable agent's stored ``bot_params``, could fill
# them in for every agent of the tree it starts. So are the platform services'
# URLs: their clients send the caller's credentials there.
_SETUP_ONLY_PARAMS: Set[str] = {
    "sub_agent_limits_configuration",
    "tool_policy_configuration",
    "system_prompt",
    "system_prompt_provider_configuration",
    "max_nesting_level",
    "repl_provider_configuration",
    "chat_service_url",
    "zav_notes_api_host",
    "zav_pipeline_service_url",
    "zav_recommendation_service_url",
    "zav_registration_api_host",
    "zav_retriever_host",
    "zav_saved_results_url",
    "zav_user_documents_api_host",
}
# Each tool rule source's own block (``<name>_rule_source_configuration``) is
# tool policy too: a request filling in ``enabled: false`` would switch the rule
# off for its turn, and which MCP servers receive the user's files
# (``my_documents``) is the admin's choice. A system prompt source's block is
# the agent's prompt. An audio or video source's block names the service and
# the tenant's or the pod's credentials it uses: a request filling one in would
# switch on a source the setup left off. A REPL sandbox's block holds the limits
# code runs under.
_SETUP_ONLY_SUFFIXES = (
    "_rule_source_configuration",
    "_system_prompt_source_configuration",
    "_audio_transcription_configuration",
    "_video_captioning_configuration",
    "_repl_sandbox_configuration",
)

# Fields of a configuration block only the agent setup sets. Which MCP servers
# an agent uses, mounted or defined inline, is the admin's choice; a request may
# only narrow it (``selected_servers``), and leaves its confirmation default
# as the setup set it. So are the paths a source reads or writes, the URLs the
# server fetches and the database the SQL tools query.
_SETUP_ONLY_FIELDS: Dict[str, Set[str]] = {
    "mcp_tools_provider_configuration": {"mounts", "servers", "confirmation_default"},
    "agent_delegation_provider_configuration": {"sub_agent_approvals"},
    "sub_agent_tool_source_configuration": {"sub_agent_approvals"},
    "disk_instruction_source_configuration": {"instructions_directories"},
    "disk_skills_source_configuration": {"skills_directories"},
    "disk_rubric_source_configuration": {"rubrics_directories"},
    "file_attempt_store_configuration": {"directory"},
    "file_memory_store_configuration": {"file_path"},
    "file_notification_channel_configuration": {"directory"},
    "local_file_mcp_oauth_integration_store_configuration": {"file_path"},
    "platform_docs_tools_source_configuration": {"docs_base_url"},
    "refiner_configuration": {"ledger_path"},
    "sql_database_tools_source_configuration": {
        "connection_string",
        "connection_string_ref",
    },
}

__all__ = [
    "_PROTECTED_HANDLER_PARAMS",
    "sanitize_bot_params",
]


def sanitize_bot_params(bot_params: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Return a copy of *bot_params* with security-critical keys stripped.

    This prevents callers from overriding values like ``tenant`` or
    ``request_headers`` that are controlled by the upstream service layer.
    """

    if not bot_params:
        return {}

    # Remove any keys that clash with protected or setup-only parameters. A
    # block with setup-only fields is kept only as a dict: the resolver also
    # parses a JSON string, which would carry those fields past the strip.
    sanitized: Dict[str, Any] = {}
    dropped: List[str] = []
    for k, v in bot_params.items():
        if (
            k in _PROTECTED_HANDLER_PARAMS
            or k in _SETUP_ONLY_PARAMS
            or k.endswith(_SETUP_ONLY_SUFFIXES)
            or (k in _SETUP_ONLY_FIELDS and not isinstance(v, dict))
        ):
            dropped.append(k)
        elif k in _SETUP_ONLY_FIELDS:
            sanitized[k] = {
                field: value
                for field, value in v.items()
                if field not in _SETUP_ONLY_FIELDS[k]
            }
            dropped.extend(
                f"{k}.{field}" for field in v if field in _SETUP_ONLY_FIELDS[k]
            )
        else:
            sanitized[k] = v
    if dropped:
        logger.info(f"Dropped bot_params keys only the setup sets: {sorted(dropped)}")
    return sanitized
