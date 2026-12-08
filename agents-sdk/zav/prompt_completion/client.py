import enum
import math
import os
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple, Union, overload

from typing_extensions import AsyncIterator, Literal, NotRequired, TypedDict
from zav.llm_domain import (
    LLMModelConfiguration,
    ToolSearchMethodSettings,
    ToolSearchMode,
)
from zav.llm_tracing import Span
from zav.pydantic_compat import (
    PYDANTIC_V2,
    BaseModel,
    ConfigDict,
    Field,
    root_validator,
)

TokenScore = Dict[str, float]


class PromptAnswer(TypedDict):
    text: str


class PromptAnswerWithLogits(PromptAnswer):
    token_scores: List[TokenScore]


class PromptResponse(BaseModel):
    error: Optional[Exception] = None
    prompt_answer: Optional[Union[PromptAnswer, PromptAnswerWithLogits]] = None

    if PYDANTIC_V2:
        model_config = ConfigDict(arbitrary_types_allowed=True)
    else:

        class Config:
            arbitrary_types_allowed = True


class ChatMessageSender(str, enum.Enum):
    USER = "user"
    BOT = "bot"
    FUNCTION = "function"
    TOOL = "tool"
    DEVELOPER = "developer"
    SYSTEM = "system"


class FunctionCallRequest(BaseModel):
    function_name: str
    function_params: Optional[Dict[str, Any]] = None


class FunctionCallResponse(BaseModel):
    function_name: str
    function_response: Optional[str] = None


class ToolCallRequest(BaseModel):
    id: str
    function_call_request: FunctionCallRequest


class ToolCallResponse(BaseModel):
    id: str
    tool_response: Optional[str] = None
    is_error: bool = False


class DocumentContentPart(BaseModel):
    document_base64: str
    mime_type: str


class ImageContentPart(BaseModel):
    image_uri: str

    @root_validator()
    @classmethod
    def check_image_length(cls, values):
        if PYDANTIC_V2:
            image_uri = values.image_uri or ""
        else:
            image_uri = values.get("image_uri", "")

        image_byte_limit = int(os.getenv("IMAGE_BYTE_LIMIT", 20_000_000))
        # The 50 is a buffer for additional metadata
        max_base64_length = 4 * math.ceil(image_byte_limit / 3) + 50
        if len(image_uri) > max_base64_length:
            raise ValueError(f"Image URI length exceeds {image_byte_limit} characters.")
        return values


class ContentPart(BaseModel):
    text: Optional[str] = None
    image: Optional[ImageContentPart] = None
    document: Optional[DocumentContentPart] = None


class ChatMessage(BaseModel):
    sender: ChatMessageSender
    content: str
    image_uri: Optional[str] = None
    content_parts: Optional[List[ContentPart]] = None
    function_call_request: Optional[FunctionCallRequest] = None
    function_call_response: Optional[FunctionCallResponse] = None
    tool_call_requests: Optional[List[ToolCallRequest]] = None
    tool_call_responses: Optional[List[ToolCallResponse]] = None
    response_replay_items: Optional[List[Dict[str, Any]]] = None
    reasoning_summary: Optional[str] = None

    def __str__(self) -> str:
        # TODO: This gets logged by the chat service. We should probably obfuscate the
        # parts that contain sensitive information. (eg: self.content is raw user input)
        str_repr = f"[{self.sender.value.upper()}]"
        if self.content:
            str_repr += f" {self.content}"
        if self.image_uri:
            str_repr += f" [img:{self.image_uri[:10]}...]"
        if self.function_call_request:
            fn_name = self.function_call_request.function_name
            fn_params = self.function_call_request.function_params
            str_repr += f" {fn_name}({fn_params})"
        if self.function_call_response:
            fn_name = self.function_call_response.function_name
            fn_response = self.function_call_response.function_response
            str_repr += f" {fn_name}() → {fn_response}"
        if self.tool_call_requests:
            tool_str_reprs = []
            for tool_call_request in self.tool_call_requests:
                fn_name = tool_call_request.function_call_request.function_name
                fn_params = tool_call_request.function_call_request.function_params
                tool_str_reprs.append(f"{fn_name}({fn_params})")
            str_repr += f" [{', '.join(tool_str_reprs)}]"
        if self.tool_call_responses and self.tool_call_requests:
            tool_str_reprs = []
            for tool_call_request, tool_call_response in zip(
                self.tool_call_requests, self.tool_call_responses
            ):
                fn_name = tool_call_request.function_call_request.function_name
                fn_response = tool_call_response.tool_response
                tool_str_reprs.append(f"{fn_name}() → {fn_response}")
            str_repr += f" [{', '.join(tool_str_reprs)}]"

        return str_repr


class ChatUsage(BaseModel):
    input_tokens: int = Field(
        description="The whole prompt as the provider counted it, cached tokens "
        "included."
    )
    output_tokens: int


class ChatResponse(BaseModel):
    error: Optional[Exception] = None
    chat_message: Optional[ChatMessage] = None
    usage: Optional[ChatUsage] = None

    if PYDANTIC_V2:
        model_config = ConfigDict(arbitrary_types_allowed=True)
    else:

        class Config:
            arbitrary_types_allowed = True


class BotConversation(BaseModel):
    bot_setup_description: Optional[str] = None
    messages: List[ChatMessage]


class PromptTooLargeError(Exception):
    """Raised when prompt is too large for the API provider to handle."""

    def __init__(self, message: str, extra_tokens: Optional[int] = None):
        super().__init__(message)
        self.extra_tokens = extra_tokens


class RateLimitError(Exception):
    """Raised when the API provider rejects the request for exceeding a rate limit."""

    def __init__(self, message: str, retry_after_seconds: Optional[float] = None):
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds


class ContentFilterError(Exception):
    """The provider blocked the request under its content/safety policy.

    Deterministic and terminal: unlike a rate limit, retrying the same input
    produces the same block, so callers must not requeue it.
    """


class BaseCompletionClient(ABC):
    @classmethod
    @abstractmethod
    def from_configuration(
        cls,
        vendor_configuration,
        model_configuration: LLMModelConfiguration,
        span: Optional[Span] = None,
    ) -> "BaseCompletionClient":
        raise NotImplementedError

    @classmethod
    def warm_up(cls) -> None:
        """Pay the client's one-time per-process costs before the first request."""


class ImageGenerationRequest(BaseModel):
    prompt: str
    aspect_ratio: Tuple[int, int] = (1, 1)
    background: Optional[Literal["transparent", "opaque"]] = Field(
        None,
        description="Unset leaves it to the vendor. Ignored by clients whose "
        "vendor has no such option.",
    )
    user: Optional[str] = None
    timeout_seconds: Optional[float] = None

    @root_validator()
    @classmethod
    def check_aspect_ratio(cls, values):
        if PYDANTIC_V2:
            aspect_ratio = values.aspect_ratio
        else:
            aspect_ratio = values.get("aspect_ratio", (1, 1))
        if min(aspect_ratio) < 1:
            raise ValueError("aspect_ratio sides must be positive")
        return values


class ImageUsage(BaseModel):
    input_tokens: int
    output_tokens: int
    total_tokens: int


class ImageGenerationResult(BaseModel):
    image_bytes: bytes
    mime_type: str
    width: int
    height: int
    revised_prompt: Optional[str] = None
    usage: Optional[ImageUsage] = None


class ImageGenerationClient(BaseCompletionClient):
    """Raises RateLimitError when the provider throttles the call and
    ContentFilterError when its safety system rejects the prompt or the
    generated image; other provider errors propagate unchanged."""

    @abstractmethod
    async def generate(self, request: ImageGenerationRequest) -> ImageGenerationResult:
        raise NotImplementedError


class PromptCompletionClient(BaseCompletionClient):
    @abstractmethod
    async def complete(
        self, prompts: List[str], max_tokens: int
    ) -> List[PromptResponse]:

        raise NotImplementedError


class PromptCompletionWithLogitsClient(BaseCompletionClient):
    @abstractmethod
    async def complete(
        self, prompts: List[str], max_tokens: int
    ) -> List[PromptResponse]:

        raise NotImplementedError


class ChatClientRequest(TypedDict):
    conversation: BotConversation
    max_tokens: NotRequired[int]
    functions: NotRequired[List[Dict]]
    tools: NotRequired[List[Dict]]
    tool_choice: NotRequired[str]
    logprobs: NotRequired[bool]
    parallel_tool_calls: NotRequired[bool]
    seed: NotRequired[int]
    reasoning_effort: NotRequired[str]
    verbosity: NotRequired[str]
    # The caller's enabled tool search methods for deferred tools, preferred
    # first; the first one the model supports is used.
    tool_search: NotRequired[List[ToolSearchMethodSettings]]
    # Set by the tool search client for the vendor adapter: the method whose
    # vendor protocol encodes the deferred tools.
    tool_search_method: NotRequired[ToolSearchMode]


class ChatCompletionClient(BaseCompletionClient):
    @abstractmethod
    @overload
    async def complete(  # type: ignore
        self, request: ChatClientRequest, stream: Literal[False] = False
    ) -> ChatResponse:
        pass

    @abstractmethod
    @overload
    async def complete(
        self, request: ChatClientRequest, stream: Literal[True] = True
    ) -> AsyncIterator[ChatResponse]:
        pass

    @abstractmethod
    @overload
    async def complete(
        self, request: ChatClientRequest, stream: bool = False
    ) -> Union[AsyncIterator[ChatResponse], ChatResponse]:
        pass

    @abstractmethod
    async def complete(
        self,
        request: ChatClientRequest,
        stream: Union[Literal[True, False], bool] = False,
    ) -> Union[AsyncIterator[ChatResponse], ChatResponse]:

        raise NotImplementedError
