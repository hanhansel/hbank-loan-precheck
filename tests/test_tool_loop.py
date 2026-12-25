"""ToolAgent's tool loop with a fake client: no API key, no network."""

from types import SimpleNamespace

import pytest
from google.genai import types

import src.llm as llm


def _tool_request(name, **args):
    call = types.FunctionCall(name=name, args=args)
    content = types.Content(role="model", parts=[types.Part(function_call=call)])
    return SimpleNamespace(candidates=[SimpleNamespace(content=content)], function_calls=[call], text=None)


def _text_reply(text):
    content = types.Content(role="model", parts=[types.Part(text=text)])
    return SimpleNamespace(candidates=[SimpleNamespace(content=content)], function_calls=None, text=text)


class FakeClient:
    """Stands in for genai.Client: returns scripted responses and records every request."""

    def __init__(self, responses):
        self.requests = []
        responses = list(responses)

        def generate_content(model, contents, config):
            self.requests.append({"model": model, "contents": list(contents)})
            return responses.pop(0)

        self.models = SimpleNamespace(generate_content=generate_content)


@pytest.fixture
def make_agent(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    def make(responses, tool_functions):
        fake = FakeClient(responses)
        monkeypatch.setattr(llm.genai, "Client", lambda api_key: fake)
        agent = llm.ToolAgent("system prompt", [], tool_functions, model="test-model")
        return agent, fake

    return make


def test_ask_runs_requested_tool_logs_it_and_returns_final_text(make_agent):
    calls = []

    def run_precheck(loan_amnt, term_months):
        calls.append((loan_amnt, term_months))
        return {"status": "likely"}

    agent, fake = make_agent(
        [_tool_request("run_precheck", loan_amnt=10000, term_months="36"), _text_reply("It looks likely.")],
        {"run_precheck": run_precheck},
    )
    answer = agent.ask("Can I borrow $10,000?")

    assert answer == "It looks likely."
    assert calls == [(10000, "36")]
    assert agent.tool_log == [
        {"tool": "run_precheck", "args": {"loan_amnt": 10000, "term_months": "36"}, "result": {"status": "likely"}}
    ]
    assert [r["model"] for r in fake.requests] == ["test-model", "test-model"]
    # the second request carries the tool result back to the model
    tool_turn = fake.requests[1]["contents"][-1]
    assert tool_turn.parts[0].function_response.response == {"result": {"status": "likely"}}


def test_unknown_tool_returns_an_error_instead_of_crashing(make_agent):
    agent, _ = make_agent([_tool_request("delete_everything"), _text_reply("Sorry, I can't do that.")], {})
    answer = agent.ask("Do something odd")

    assert answer == "Sorry, I can't do that."
    assert agent.tool_log == [
        {"tool": "delete_everything", "args": {}, "result": {"error": "Unknown tool: delete_everything"}}
    ]


def test_tool_agent_needs_the_chat_model_setting(monkeypatch):
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    with pytest.raises(RuntimeError, match="GEMINI_MODEL"):
        llm.ToolAgent("system prompt", [], {}, model=None)
