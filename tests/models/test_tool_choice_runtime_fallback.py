from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast
from unittest.mock import AsyncMock

import httpx2
import pytest
from openai import APIStatusError, AsyncOpenAI
from openai.types import CompletionUsage, responses
from openai.types.chat import ChatCompletion, ChatCompletionChunk
from openai.types.chat.chat_completion_chunk import (
    Choice as ChunkChoice,
    ChoiceDelta,
    ChoiceDeltaToolCall,
    ChoiceDeltaToolCallFunction,
)
from openai.types.chat.chat_completion_message import ChatCompletionMessage
from openai.types.chat.chat_completion_message_function_tool_call import (
    ChatCompletionMessageFunctionToolCall,
    Function,
)
from openai.types.responses import ResponseFunctionToolCall
from pydantic import BaseModel

from pydantic_ai import Agent, ModelFeatureUnsupportedError, ModelResponse
from pydantic_ai.models import Model
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel
from pydantic_ai.models.openai._errors import forced_tool_choice_rejection
from pydantic_ai.output import ToolOutput
from pydantic_ai.providers.openai import OpenAIProvider

from .mock_async_stream import MockAsyncStream
from .mock_openai import MockOpenAI, MockOpenAIResponses, completion_message, response_message


class City(BaseModel):
    city: str
    country: str


def _tool_choice_rejection(
    message: str = 'only "auto" is supported for tool_choice', *, status_code: int = 400
) -> APIStatusError:
    return APIStatusError(
        message,
        response=httpx2.Response(status_code=status_code, request=httpx2.Request('POST', 'https://example.com/v1')),
        body={'error': {'message': message}},
    )


def _chat_tool_call(name: str, arguments: str, call_id: str) -> ChatCompletion:
    return completion_message(
        ChatCompletionMessage(
            role='assistant',
            content=None,
            tool_calls=[
                ChatCompletionMessageFunctionToolCall(
                    id=call_id, type='function', function=Function(name=name, arguments=arguments)
                )
            ],
        )
    )


def _responses_tool_call(name: str, arguments: str, call_id: str) -> responses.Response:
    return response_message(
        [
            ResponseFunctionToolCall(
                id=f'item_{call_id}',
                call_id=call_id,
                name=name,
                arguments=arguments,
                type='function_call',
                status='completed',
            )
        ]
    )


def _chat_tool_call_stream(name: str, arguments: str, call_id: str) -> MockAsyncStream[ChatCompletionChunk]:
    chunk = ChatCompletionChunk(
        id='123',
        choices=[
            ChunkChoice(
                index=0,
                delta=ChoiceDelta(
                    role='assistant',
                    tool_calls=[
                        ChoiceDeltaToolCall(
                            index=0,
                            id=call_id,
                            type='function',
                            function=ChoiceDeltaToolCallFunction(name=name, arguments=arguments),
                        )
                    ],
                ),
                finish_reason='tool_calls',
            )
        ],
        created=1704067200,
        model='custom-model',
        object='chat.completion.chunk',
        usage=CompletionUsage(completion_tokens=1, prompt_tokens=2, total_tokens=3),
    )
    return MockAsyncStream(iter([chunk]))


async def _assert_implicit_forcing_falls_back_for_run(model: Model, create: AsyncMock, *, calls: Sequence[Any]) -> None:
    create.side_effect = [_tool_choice_rejection(), *calls]
    agent = Agent(model, output_type=ToolOutput(City))

    @agent.tool_plain
    def get_country() -> str:
        return 'France'

    result = await agent.run('Which city is the Eiffel Tower in?')

    assert result.output == City(city='Paris', country='France')
    assert [call.kwargs['tool_choice'] for call in create.await_args_list] == ['required', 'auto', 'auto']
    first_response = result.all_messages()[1]
    assert isinstance(first_response, ModelResponse)
    assert first_response.failed_attempts is not None
    assert [(attempt.kind, attempt.error) for attempt in first_response.failed_attempts] == [
        ('retry', 'ModelFeatureUnsupportedError: only "auto" is supported for tool_choice')
    ]

    create.reset_mock()
    create.side_effect = [calls[-1]]
    second_result = await agent.run('Which city is the Eiffel Tower in?')

    assert second_result.output == City(city='Paris', country='France')
    assert [call.kwargs['tool_choice'] for call in create.await_args_list] == ['required']


async def test_chat_implicit_forcing_falls_back_for_run(allow_model_requests: None) -> None:
    """A simulated provider rejection pins request payloads that a VCR matcher would not reliably inspect."""
    client = MockOpenAI()
    create = AsyncMock()
    client.chat_completions_create = create
    model = OpenAIChatModel('custom-model', provider=OpenAIProvider(openai_client=cast(AsyncOpenAI, client)))

    await _assert_implicit_forcing_falls_back_for_run(
        model,
        create,
        calls=[
            _chat_tool_call('get_country', '{}', 'country'),
            _chat_tool_call('final_result', '{"city":"Paris","country":"France"}', 'result'),
        ],
    )


async def test_responses_implicit_forcing_falls_back_for_run(allow_model_requests: None) -> None:
    """A simulated provider rejection pins request payloads that a VCR matcher would not reliably inspect."""
    client = MockOpenAIResponses()
    create = AsyncMock()
    client.responses_create = create
    model = OpenAIResponsesModel('custom-model', provider=OpenAIProvider(openai_client=cast(AsyncOpenAI, client)))

    await _assert_implicit_forcing_falls_back_for_run(
        model,
        create,
        calls=[
            _responses_tool_call('get_country', '{}', 'country'),
            _responses_tool_call('final_result', '{"city":"Paris","country":"France"}', 'result'),
        ],
    )


async def test_explicit_forcing_is_not_downgraded(allow_model_requests: None) -> None:
    """A simulated rejection proves an explicit choice is preserved without relying on a live incompatible API."""
    client = MockOpenAI()
    create = AsyncMock(side_effect=_tool_choice_rejection())
    client.chat_completions_create = create
    model = OpenAIChatModel('custom-model', provider=OpenAIProvider(openai_client=cast(AsyncOpenAI, client)))
    agent = Agent(model, output_type=ToolOutput(City), model_settings={'tool_choice': ['final_result']})

    with pytest.raises(ModelFeatureUnsupportedError) as exc_info:
        await agent.run('Which city is the Eiffel Tower in?')

    assert exc_info.value.feature == 'tool_choice'
    assert create.await_count == 1


async def test_stream_implicit_forcing_falls_back_for_run(allow_model_requests: None) -> None:
    """A simulated opening failure covers stream recovery, which a normal response cassette cannot exercise."""
    client = MockOpenAI()
    create = AsyncMock(
        side_effect=[
            _tool_choice_rejection(),
            _chat_tool_call_stream('get_country', '{}', 'country'),
            _chat_tool_call_stream('final_result', '{"city":"Paris","country":"France"}', 'result'),
        ]
    )
    client.chat_completions_create = create
    model = OpenAIChatModel('custom-model', provider=OpenAIProvider(openai_client=cast(AsyncOpenAI, client)))
    agent = Agent(model, output_type=ToolOutput(City))

    @agent.tool_plain
    def get_country() -> str:
        return 'France'

    async with agent.run_stream('Which city is the Eiffel Tower in?') as result:
        assert await result.get_output() == City(city='Paris', country='France')

    assert [call.kwargs['tool_choice'] for call in create.await_args_list] == ['required', 'auto', 'auto']


@pytest.mark.parametrize(
    ('error', 'tool_choice'),
    [
        pytest.param(_tool_choice_rejection('invalid tool_choice'), 'required', id='no-auto-only-signal'),
        pytest.param(_tool_choice_rejection(status_code=500), 'required', id='server-error'),
        pytest.param(_tool_choice_rejection(), 'auto', id='automatic-request'),
    ],
)
def test_unrelated_status_error_is_not_forced_tool_choice_rejection(error: APIStatusError, tool_choice: object) -> None:
    """Direct classification tests pin defensive branches that no useful provider cassette should contain."""
    assert forced_tool_choice_rejection(error, 'custom-model', tool_choice) is None
