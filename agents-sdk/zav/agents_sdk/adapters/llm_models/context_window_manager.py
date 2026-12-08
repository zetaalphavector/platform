import hashlib
import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from zav.logging import logger
from zav.prompt_completion import ChatMessage as PcChatMessage
from zav.prompt_completion import ChatMessageSender as PcChatMessageSender
from zav.prompt_completion import ChatUsage
from zav.prompt_completion import ToolCallResponse as PcToolCallResponse
from zav.pydantic_compat import BaseModel, Field

from zav.agents_sdk.adapters.token_estimation import (
    CHARS_PER_TOKEN,
    count_tokens,
    truncate_to_tokens,
)
from zav.agents_sdk.domain.agent_dependency import AgentDependencyFactory
from zav.agents_sdk.domain.tools import Tool

_DEFAULT_RETRIEVAL_LIMIT = 40_000
_COMPACTED_SHARE_OF_BUDGET = 0.5

_RETRIEVAL_HINT = (
    "\n\n---\n\n[Rest of the output is virtualized. "
    'When needed, use retrieve_tool_output(tool_call_id="{tool_call_id}", '
    "offset=0, limit={limit}) "
    "to read sections."
    "\n\nFull output: {total_chars:,} chars (~{total_tokens:,} tokens). "
    "Context budget: {budget:,} tokens.]"
)

_BOT_RETRIEVAL_HINT = (
    "\n\n---\n\n[Rest of the output is virtualized. "
    'When needed, use retrieve_message(message_id="{message_id}", '
    "offset=0, limit={limit}) "
    "to read sections."
    "\n\nFull response: {total_chars:,} chars (~{total_tokens:,} tokens). "
    "Context budget: {budget:,} tokens.]"
)


class ContextWindowConfiguration(BaseModel):
    enabled: bool = Field(
        False,
        description="Enable automatic context window management.",
    )
    max_context_tokens: int = Field(
        120_000,
        description=(
            "Target token budget. When the conversation exceeds this, "
            "old tool outputs and bot responses are replaced with "
            "truncated previews and retrieval pointers."
        ),
    )
    preview_tokens: int = Field(
        200,
        description=(
            "Number of tokens to keep as a preview when replacing "
            "a tool output or bot response with a retrieval pointer."
        ),
    )


def _message_chars(message: PcChatMessage) -> int:
    total = len(message.content or "")
    if message.content_parts:
        for part in message.content_parts:
            total += len(part.text or "")
            if part.image:
                total += len(part.image.image_uri or "")
            if part.document:
                total += len(part.document.document_base64 or "")
    if message.image_uri:
        total += len(message.image_uri)
    if message.tool_call_requests:
        for tcr in message.tool_call_requests:
            total += len(tcr.function_call_request.function_name or "")
            params = tcr.function_call_request.function_params
            if params:
                total += len(json.dumps(params, default=str))
    if message.tool_call_responses:
        for tcr in message.tool_call_responses:
            total += len(tcr.tool_response or "")
    if message.function_call_request:
        total += len(message.function_call_request.function_name or "")
        fn_params = message.function_call_request.function_params
        if fn_params:
            total += len(json.dumps(fn_params, default=str))
    if message.function_call_response:
        total += len(message.function_call_response.function_response or "")
    if message.response_replay_items:
        total += len(
            json.dumps(
                message.response_replay_items, default=str, separators=(",", ":")
            )
        )
    return total


@dataclass(frozen=True)
class _CountedRequest:
    chars: int
    tokens: int


def _make_preview(text: str, max_tokens: int, hint: str) -> str:
    preview = truncate_to_tokens(text, max_tokens)
    return preview + hint


def _message_id(content: str) -> str:
    return hashlib.sha256(content.encode()).hexdigest()[:16]


def _pointer(entry: Dict[str, Any], preview_tokens: int, budget: int) -> str:
    template = (
        _RETRIEVAL_HINT if entry["type"] == "tool_response" else _BOT_RETRIEVAL_HINT
    )
    text = entry["text"]
    hint = template.format(
        tool_call_id=entry["id"],
        message_id=entry["id"],
        total_chars=len(text),
        total_tokens=count_tokens(text),
        budget=budget,
        limit=min(_DEFAULT_RETRIEVAL_LIMIT, len(text)),
    )
    return _make_preview(text, preview_tokens, hint)


def _with_tool_response(
    message: PcChatMessage, resp_idx: int, text: str
) -> PcChatMessage:
    responses = list(message.tool_call_responses or [])
    tcr = responses[resp_idx]
    responses[resp_idx] = PcToolCallResponse(
        id=tcr.id, tool_response=text, is_error=tcr.is_error
    )
    return PcChatMessage(
        sender=message.sender,
        content=message.content,
        image_uri=message.image_uri,
        content_parts=message.content_parts,
        function_call_request=message.function_call_request,
        function_call_response=message.function_call_response,
        tool_call_requests=message.tool_call_requests,
        tool_call_responses=responses,
        response_replay_items=message.response_replay_items,
        reasoning_summary=message.reasoning_summary,
    )


def _with_bot_content(message: PcChatMessage, text: str) -> PcChatMessage:
    return PcChatMessage(
        sender=message.sender,
        content=text,
        image_uri=message.image_uri,
        content_parts=message.content_parts,
        function_call_request=message.function_call_request,
        function_call_response=message.function_call_response,
        tool_call_requests=message.tool_call_requests,
        tool_call_responses=message.tool_call_responses,
        response_replay_items=message.response_replay_items,
        reasoning_summary=message.reasoning_summary,
    )


def _with_entry(
    message: PcChatMessage, entry: Dict[str, Any], text: str
) -> PcChatMessage:
    if entry["type"] == "tool_response":
        return _with_tool_response(message, entry["resp_idx"], text)
    return _with_bot_content(message, text)


def _collect_compactable_entries(
    messages: List[PcChatMessage],
) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []

    for msg_idx, message in enumerate(messages):
        if message.tool_call_responses:
            for resp_idx, tcr in enumerate(message.tool_call_responses):
                text = tcr.tool_response or ""
                tokens = count_tokens(text)
                if tokens > 0:
                    entries.append(
                        {
                            "msg_idx": msg_idx,
                            "resp_idx": resp_idx,
                            "type": "tool_response",
                            "tokens": tokens,
                            "text": text,
                            "id": tcr.id,
                        }
                    )

        if (
            message.sender == PcChatMessageSender.BOT
            and message.content
            and not message.tool_call_requests
        ):
            tokens = count_tokens(message.content)
            if tokens > 0:
                entries.append(
                    {
                        "msg_idx": msg_idx,
                        "type": "bot_content",
                        "tokens": tokens,
                        "text": message.content,
                        "id": _message_id(message.content),
                    }
                )

    return entries


class ContextWindowManager:
    def __init__(self, config: ContextWindowConfiguration):
        self.__config = config
        self.__store: Dict[str, str] = {}
        self.__last_estimated_tokens: int = 0
        self.__reserved_tokens = 0
        self.__fixed_chars = 0
        self.__request_chars = 0
        self.__counted: Optional[_CountedRequest] = None
        self.__overflow_limit: Optional[int] = None
        self.__pointers: Dict[str, str] = {}
        self.__sent: List[PcChatMessage] = []

    @property
    def store(self) -> Dict[str, str]:
        return self.__store

    def needs_compaction(
        self,
        messages: List[PcChatMessage],
        bot_setup_description: Optional[str] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        max_tokens: Optional[int] = None,
    ) -> bool:
        if not self.__config.enabled:
            return False
        self.__fixed_chars = len(bot_setup_description or "") + (
            len(json.dumps(tools, default=str)) if tools else 0
        )
        self.__sent = self.__with_pointers(messages)
        self.__request_chars = self.__fixed_chars + sum(
            map(_message_chars, self.__sent)
        )
        self.__last_estimated_tokens = self.__estimate(self.__request_chars)
        self.__reserved_tokens = max_tokens or 0
        return (
            bool(self.__pointers)
            or self.__overflow_limit is not None
            or self.__last_estimated_tokens + self.__reserved_tokens
            > self.__config.max_context_tokens
        )

    def record_usage(self, usage: ChatUsage) -> None:
        self.__counted = _CountedRequest(
            chars=self.__request_chars, tokens=usage.input_tokens
        )

    def record_overflow(self, extra_tokens: Optional[int]) -> bool:
        if not self.__config.enabled or not self.__can_free_tokens():
            return False
        logger.warning(
            "Context window overflow: the provider refused a request of ~%d "
            "estimated tokens, %s tokens over",
            self.__last_estimated_tokens,
            extra_tokens,
        )
        self.__overflow_limit = (
            max(0, self.__last_estimated_tokens - extra_tokens)
            if extra_tokens is not None
            else 0
        )
        return True

    def __can_free_tokens(self) -> bool:
        return any(self.__savings(entry) > 0 for entry in self.__compactable())

    def __compactable(self) -> List[Dict[str, Any]]:
        written = set(self.__pointers.values())
        return [
            entry
            for entry in _collect_compactable_entries(self.__sent)
            if entry["text"] not in written
        ]

    def __savings(self, entry: Dict[str, Any]) -> int:
        pointer = _pointer(
            entry, self.__config.preview_tokens, self.__config.max_context_tokens
        )
        return entry["tokens"] - count_tokens(pointer)

    def __with_pointers(self, messages: List[PcChatMessage]) -> List[PcChatMessage]:
        result = list(messages)
        for entry in _collect_compactable_entries(messages):
            pointer = self.__pointers.get(entry["id"])
            if pointer is not None:
                idx = entry["msg_idx"]
                result[idx] = _with_entry(result[idx], entry, pointer)
        return result

    def __estimate(self, request_chars: int) -> int:
        if self.__counted is None:
            return int(request_chars / CHARS_PER_TOKEN)
        return self.__counted.tokens + int(
            (request_chars - self.__counted.chars) / CHARS_PER_TOKEN
        )

    async def compact(
        self,
        messages: List[PcChatMessage],
        system_prompt: Optional[str] = None,
    ) -> List[PcChatMessage]:
        result = self.__with_pointers(messages)
        self.__sent = result
        total_before = self.__last_estimated_tokens
        budget = self.__config.max_context_tokens
        target = int(budget * _COMPACTED_SHARE_OF_BUDGET)
        tokens_to_free = 0
        if self.__overflow_limit is not None:
            tokens_to_free = max(
                total_before + self.__reserved_tokens - target,
                total_before - self.__overflow_limit,
            )
            self.__overflow_limit = None
        elif total_before + self.__reserved_tokens > budget:
            tokens_to_free = total_before + self.__reserved_tokens - target
        if tokens_to_free <= 0:
            return result

        logger.info(
            "Context window management: %d messages, ~%d tokens (budget: %d tokens)",
            len(messages),
            total_before,
            budget,
        )
        compacted = 0
        freed = 0
        for entry in sorted(self.__compactable(), key=lambda e: e["msg_idx"]):
            if freed >= tokens_to_free:
                break
            saved = self.__savings(entry)
            if saved <= 0:
                continue
            pointer = _pointer(entry, self.__config.preview_tokens, budget)
            self.__pointers[entry["id"]] = pointer
            self.__store.setdefault(entry["id"], entry["text"])
            idx = entry["msg_idx"]
            result[idx] = _with_entry(result[idx], entry, pointer)
            compacted += 1
            freed += saved

        self.__request_chars = self.__fixed_chars + sum(map(_message_chars, result))
        total_after = self.__estimate(self.__request_chars)
        self.__last_estimated_tokens = total_after
        logger.info(
            "Context window compacted: %d payloads replaced with pointers, "
            "~%d -> ~%d tokens (%.0f%% reduction), %d outputs stored for retrieval",
            compacted,
            total_before,
            total_after,
            (1 - total_after / total_before) * 100 if total_before > 0 else 0,
            len(self.__store),
        )

        return result

    def retrieve(
        self, identifier: str, offset: int = 0, limit: int = _DEFAULT_RETRIEVAL_LIMIT
    ) -> Optional[str]:
        content = self.__store.get(identifier)
        if content is None:
            return None
        chunk = content[offset : offset + limit]
        total_chars = len(content)
        end = offset + len(chunk)
        if end < total_chars:
            chunk += (
                f"\n\n[Showing chars {offset:,}-{end:,} of {total_chars:,}. "
                f"Call again with offset={end} to continue reading.]"
            )
        return chunk

    def get_tools(self) -> List[Tool]:
        if not self.__config.enabled or not self.__store:
            return []

        def retrieve_tool_output(
            tool_call_id: str,
            offset: int = 0,
            limit: int = _DEFAULT_RETRIEVAL_LIMIT,
        ) -> str:
            """Retrieve a section of a previously truncated tool call output.

            When context window management replaces old tool outputs with
            previews, use this tool to read the original output in chunks.
            Use offset and limit to control which section to read.

            Args:
                tool_call_id: The tool call ID shown in the truncation notice.
                offset: Character offset to start reading from (default: 0).
                limit: Maximum characters to return (default: 40000).
            """
            result = self.retrieve(tool_call_id, offset, limit)
            if result is None:
                return f"No stored output found for tool_call_id='{tool_call_id}'"
            return result

        def retrieve_message(
            message_id: str,
            offset: int = 0,
            limit: int = _DEFAULT_RETRIEVAL_LIMIT,
        ) -> str:
            """Retrieve a section of a previously truncated message.

            When context window management replaces old bot responses with
            previews, use this tool to read the original response in chunks.
            Use offset and limit to control which section to read.

            Args:
                message_id: The message ID shown in the truncation notice.
                offset: Character offset to start reading from (default: 0).
                limit: Maximum characters to return (default: 40000).
            """
            result = self.retrieve(message_id, offset, limit)
            if result is None:
                return f"No stored message found for message_id='{message_id}'"
            return result

        return [
            Tool.from_callable(
                executable=retrieve_tool_output,
                name="retrieve_tool_output",
                description=(
                    "Retrieve a section of a previously truncated tool call output. "
                    "Use offset and limit to read specific sections."
                ),
                # streaming_config=ToolStreamingConfig(
                #     running_text="Retrieving previous tool memory...",
                #     completed_text="Retrieved previous tool memory",
                # ),
            ),
            Tool.from_callable(
                executable=retrieve_message,
                name="retrieve_message",
                description=(
                    "Retrieve a section of a previously truncated message. "
                    "Use offset and limit to read specific sections."
                ),
                # streaming_config=ToolStreamingConfig(
                #     running_text="Retrieving previous message memory...",
                #     completed_text="Retrieved previous message memory",
                # ),
            ),
        ]


class ContextWindowManagerFactory(AgentDependencyFactory):

    @classmethod
    def create(
        cls,
        context_window_configuration: ContextWindowConfiguration = (
            ContextWindowConfiguration()
        ),
    ) -> ContextWindowManager:
        return ContextWindowManager(config=context_window_configuration)
