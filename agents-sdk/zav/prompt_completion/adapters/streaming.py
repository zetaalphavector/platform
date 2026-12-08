from typing import AsyncIterator, Optional

from zav.prompt_completion.client import ChatResponse


async def with_usage_on_last(
    responses: AsyncIterator[ChatResponse],
) -> AsyncIterator[ChatResponse]:
    """Put the usage that comes after the answer on the last response.
    Hold back each response until the next one arrives.
    Give the usage of a response without a message or an error to the response
    before it, and drop that response."""
    last: Optional[ChatResponse] = None
    async for response in responses:
        if response.chat_message is None and response.error is None:
            if last is not None:
                last.usage = response.usage
            continue
        if last is not None:
            yield last
        last = response
    if last is not None:
        yield last
