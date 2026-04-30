from types import SimpleNamespace

from llm.core.types import LLMInput, Message, Role
from llm.providers.claude import ClaudeProvider


class FakeMessages:
    def __init__(self, response):
        self.response = response

    def create(self, **_params):
        return self.response


class FakeClient:
    def __init__(self, response):
        self.messages = FakeMessages(response)
        self.api_key = "test-key"


def make_provider(response):
    provider = ClaudeProvider(api_key="test-key")
    provider.client = FakeClient(response)
    return provider


def make_response(content):
    return SimpleNamespace(
        content=content,
        model="claude-test",
        usage=SimpleNamespace(input_tokens=3, output_tokens=5),
        stop_reason="tool_use",
    )


def test_generate_collects_text_and_tool_use_blocks():
    provider = make_provider(make_response([
        SimpleNamespace(type="text", text="I will search. "),
        SimpleNamespace(type="tool_use", id="toolu_1", name="search", input={"query": "claude"}),
        SimpleNamespace(type="text", text="Done."),
    ]))

    output = provider.generate(LLMInput(messages=[Message(role=Role.USER, content="Search")]))

    assert output.content == "I will search. Done."
    assert output.tool_calls is not None
    assert len(output.tool_calls) == 1
    assert output.tool_calls[0].id == "toolu_1"
    assert output.tool_calls[0].name == "search"
    assert output.tool_calls[0].arguments == {"query": "claude"}


def test_generate_collects_multiple_tool_use_blocks():
    provider = make_provider(make_response([
        SimpleNamespace(type="tool_use", id="toolu_1", name="search", input={"query": "claude"}),
        SimpleNamespace(type="tool_use", id="toolu_2", name="read", input=SimpleNamespace(path="README.md")),
    ]))

    output = provider.generate(LLMInput(messages=[Message(role=Role.USER, content="Use tools")]))

    assert output.content == ""
    assert [call.id for call in output.tool_calls or []] == ["toolu_1", "toolu_2"]
    assert (output.tool_calls or [])[1].arguments == {"path": "README.md"}
