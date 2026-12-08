import inspect
import re
from typing import Awaitable, Callable, Optional, Union

import openai
from azure.identity import (
    ClientSecretCredential,
    WorkloadIdentityCredential,
    get_bearer_token_provider,
)
from zav.llm_domain import (
    AzureOpenAIConfiguration,
    LLMModelConfiguration,
    LLMModelType,
    LLMProviderName,
)
from zav.llm_tracing import Span

from zav.prompt_completion.adapters.openai_clients import (
    OpenAiChatClient,
    OpenAiChatClient2PromptClientAdapter,
    OpenAiPromptClient,
    OpenAiPromptWithLogitsClient,
)
from zav.prompt_completion.adapters.openai_image_client import OpenAiImageClient
from zav.prompt_completion.adapters.openai_responses_client import (
    OpenAiResponsesClient,
    OpenAiResponsesClient2PromptClientAdapter,
)
from zav.prompt_completion.client_factories import (
    ChatClientFactory,
    ImageClientFactory,
    PromptClientFactory,
    PromptWithLogitsClientFactory,
)

_FIRST_API_VERSION_WITH_STREAM_USAGE = "2024-09-01"


def streams_usage(api_version: str) -> bool:
    released = re.match(r"\d{4}-\d{2}-\d{2}", api_version)
    return released is None or released.group() >= _FIRST_API_VERSION_WITH_STREAM_USAGE


def build_client(
    vendor_configuration: AzureOpenAIConfiguration,
) -> openai.AsyncAzureOpenAI:
    if vendor_configuration.auth_type == "api_key":
        assert vendor_configuration.api_key is not None
        return openai.AsyncAzureOpenAI(
            api_key=(
                vendor_configuration.api_key.api_key.get_unencrypted_secret()
                if vendor_configuration.api_key.api_key is not None
                else None
            ),
            azure_endpoint=vendor_configuration.endpoint,
            api_version=vendor_configuration.api_version,
        )

    if vendor_configuration.auth_type == "client_secret":
        if vendor_configuration.client_secret is None:
            raise ValueError(
                "client_secret auth_type requires client_secret configuration"
            )
        creds = vendor_configuration.client_secret
        client_secret = (
            creds.client_secret.get_unencrypted_secret()
            if creds.client_secret is not None
            else None
        )
        if client_secret is None:
            raise ValueError("client_secret auth_type requires a client_secret value")
        credential: Union[ClientSecretCredential, WorkloadIdentityCredential] = (
            ClientSecretCredential(
                tenant_id=creds.tenant_id,
                client_id=creds.client_id,
                client_secret=client_secret,
            )
        )
    elif vendor_configuration.auth_type == "workload_identity":
        kwargs: dict = {}
        if vendor_configuration.workload_identity is None:
            raise ValueError(
                "workload_identity auth_type requires workload_identity configuration"
            )
        wi = vendor_configuration.workload_identity
        if wi.tenant_id:
            kwargs["tenant_id"] = wi.tenant_id
        if wi.client_id:
            kwargs["client_id"] = wi.client_id
        credential = WorkloadIdentityCredential(**kwargs)
    else:
        raise ValueError(f"Unsupported auth_type: {vendor_configuration.auth_type}")

    token_provider = get_bearer_token_provider(
        credential, "https://cognitiveservices.azure.com/.default"
    )
    return openai.AsyncAzureOpenAI(
        azure_ad_token_provider=token_provider,
        azure_endpoint=vendor_configuration.endpoint,
        api_version=vendor_configuration.api_version,
    )


def _async_token_provider(
    token_provider: Callable[[], Union[str, Awaitable[str]]],
) -> Callable[[], Awaitable[str]]:
    # AsyncOpenAI awaits a callable api_key; azure.identity's provider is sync,
    # azure.identity.aio's is async. Same handling as AsyncAzureOpenAI.
    async def provide() -> str:
        token = token_provider()
        if inspect.isawaitable(token):
            token = await token
        return token

    return provide


def build_responses_client(
    vendor_configuration: AzureOpenAIConfiguration,
    client_factory: Callable = openai.AsyncOpenAI,
    client_secret_credential_factory: Callable = ClientSecretCredential,
    workload_identity_credential_factory: Callable = WorkloadIdentityCredential,
    token_provider_factory: Callable = get_bearer_token_provider,
) -> openai.AsyncOpenAI:
    endpoint = vendor_configuration.endpoint.rstrip("/")
    if not endpoint.endswith("/openai/v1"):
        endpoint = f"{endpoint}/openai/v1"
    base_url = f"{endpoint}/"

    if vendor_configuration.auth_type == "api_key":
        if vendor_configuration.api_key is None:
            raise ValueError("api_key auth_type requires api_key configuration")
        api_key = (
            vendor_configuration.api_key.api_key.get_unencrypted_secret()
            if vendor_configuration.api_key.api_key is not None
            else None
        )
    elif vendor_configuration.auth_type == "client_secret":
        if vendor_configuration.client_secret is None:
            raise ValueError(
                "client_secret auth_type requires client_secret configuration"
            )
        creds = vendor_configuration.client_secret
        client_secret = (
            creds.client_secret.get_unencrypted_secret()
            if creds.client_secret is not None
            else None
        )
        if client_secret is None:
            raise ValueError("client_secret auth_type requires a client_secret value")
        credential = client_secret_credential_factory(
            tenant_id=creds.tenant_id,
            client_id=creds.client_id,
            client_secret=client_secret,
        )
        api_key = _async_token_provider(
            token_provider_factory(credential, "https://ai.azure.com/.default")
        )
    elif vendor_configuration.auth_type == "workload_identity":
        if vendor_configuration.workload_identity is None:
            raise ValueError(
                "workload_identity auth_type requires workload_identity configuration"
            )
        creds = vendor_configuration.workload_identity
        kwargs = {}
        if creds.tenant_id:
            kwargs["tenant_id"] = creds.tenant_id
        if creds.client_id:
            kwargs["client_id"] = creds.client_id
        credential = workload_identity_credential_factory(**kwargs)
        api_key = _async_token_provider(
            token_provider_factory(credential, "https://ai.azure.com/.default")
        )
    else:
        raise ValueError(f"Unsupported auth_type: {vendor_configuration.auth_type}")

    return client_factory(api_key=api_key, base_url=base_url)


@PromptWithLogitsClientFactory.register(
    LLMProviderName.AZURE_OPENAI, LLMModelType.PROMPT_WITH_LOGITS
)
class AzureOpenAiPromptWithLogitsClient(OpenAiPromptWithLogitsClient):
    @classmethod
    def from_configuration(
        cls,
        vendor_configuration: AzureOpenAIConfiguration,
        model_configuration: LLMModelConfiguration,
        span: Optional[Span] = None,
    ) -> "AzureOpenAiPromptWithLogitsClient":
        client = build_client(vendor_configuration)
        return cls(client=client, model_configuration=model_configuration, span=span)


@PromptClientFactory.register(
    LLMProviderName.AZURE_OPENAI, LLMModelType.PROMPT_WITH_LOGITS
)
@PromptClientFactory.register(LLMProviderName.AZURE_OPENAI, LLMModelType.PROMPT)
class AzureOpenAiPromptClient(OpenAiPromptClient):
    @classmethod
    def from_configuration(
        cls,
        vendor_configuration: AzureOpenAIConfiguration,
        model_configuration: LLMModelConfiguration,
        span: Optional[Span] = None,
    ) -> "AzureOpenAiPromptClient":
        client = build_client(vendor_configuration)
        return cls(client=client, model_configuration=model_configuration, span=span)


@ChatClientFactory.register(LLMProviderName.AZURE_OPENAI, LLMModelType.CHAT)
class AzureOpenAiChatClient(OpenAiChatClient):
    @classmethod
    def from_configuration(
        cls,
        vendor_configuration: AzureOpenAIConfiguration,
        model_configuration: LLMModelConfiguration,
        span: Optional[Span] = None,
    ) -> "AzureOpenAiChatClient":
        client = build_client(vendor_configuration)
        return cls(
            client=client,
            model_configuration=model_configuration,
            span=span,
            stream_usage=streams_usage(vendor_configuration.api_version),
        )


@PromptClientFactory.register(LLMProviderName.AZURE_OPENAI, LLMModelType.CHAT)
class AzureOpenAiChatClient2PromptClientAdapter(
    OpenAiChatClient2PromptClientAdapter,
):
    @classmethod
    def from_configuration(
        cls,
        vendor_configuration: AzureOpenAIConfiguration,
        model_configuration: LLMModelConfiguration,
        span: Optional[Span] = None,
    ) -> "AzureOpenAiChatClient2PromptClientAdapter":
        chat_client = AzureOpenAiChatClient.from_configuration(
            vendor_configuration, model_configuration, span=span
        )
        return cls(chat_client=chat_client)


@ChatClientFactory.register(LLMProviderName.AZURE_OPENAI, LLMModelType.RESPONSES)
class AzureOpenAiResponsesClient(OpenAiResponsesClient):
    @classmethod
    def from_configuration(
        cls,
        vendor_configuration: AzureOpenAIConfiguration,
        model_configuration: LLMModelConfiguration,
        span: Optional[Span] = None,
    ) -> "AzureOpenAiResponsesClient":
        client = build_responses_client(vendor_configuration)
        return cls(client=client, model_configuration=model_configuration, span=span)


@PromptClientFactory.register(LLMProviderName.AZURE_OPENAI, LLMModelType.RESPONSES)
class AzureOpenAiResponsesClient2PromptClientAdapter(
    OpenAiResponsesClient2PromptClientAdapter
):
    @classmethod
    def from_configuration(
        cls,
        vendor_configuration: AzureOpenAIConfiguration,
        model_configuration: LLMModelConfiguration,
        span: Optional[Span] = None,
    ) -> "AzureOpenAiResponsesClient2PromptClientAdapter":
        chat_client = AzureOpenAiResponsesClient.from_configuration(
            vendor_configuration, model_configuration, span=span
        )
        return cls(chat_client=chat_client)


@ImageClientFactory.register(LLMProviderName.AZURE_OPENAI, LLMModelType.IMAGE)
class AzureOpenAiImageClient(OpenAiImageClient):
    @classmethod
    def from_configuration(
        cls,
        vendor_configuration: AzureOpenAIConfiguration,
        model_configuration: LLMModelConfiguration,
        span: Optional[Span] = None,
    ) -> "AzureOpenAiImageClient":
        client = build_client(vendor_configuration)
        return cls(client=client, model_configuration=model_configuration, span=span)
