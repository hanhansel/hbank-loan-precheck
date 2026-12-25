"""LLM provider layer: the Gemini API.

The rest of the project only uses `ToolAgent.ask()`. Switching to another provider means rewriting
this one file and keeping the same `ToolAgent` interface.

Settings come from the environment (or `.env`): GEMINI_API_KEY and GEMINI_MODEL (the chat model).
"""

from __future__ import annotations

import os
import time
from typing import Any, Callable

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()  # reads GEMINI_API_KEY and GEMINI_MODEL from .env, if present
DEFAULT_MODEL = os.getenv("GEMINI_MODEL")  # None if unset; checked when a ToolAgent is created


def chat_model() -> str:
    """The chat model name from GEMINI_MODEL; raises a clear error if it isn't set."""
    model = os.getenv("GEMINI_MODEL")
    if not model:
        raise RuntimeError("GEMINI_MODEL is not set. Add it to .env (see .env.example) or to the environment.")
    return model


class ToolAgent:
    """A chat that can call Python functions ("tools") and then answer with their results.

    The loop, step by step:
      1. send the conversation + the tool descriptions to the model
      2. if the model asks for a tool → run the Python function → send the result back → repeat
      3. if the model answers with text → done
    """

    def __init__(
        self,
        system_instruction: str,
        tool_declarations: list[dict[str, Any]],
        tool_functions: dict[str, Callable[..., Any]],
        model: str | None = DEFAULT_MODEL,
    ) -> None:
        self.model = model or chat_model()
        self.client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        self.tool_functions = tool_functions  # {"tool_name": python_function}
        self.config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            tools=[types.Tool(function_declarations=tool_declarations)],
        )
        self.history: list[types.Content] = []  # the whole conversation, sent every time
        self.tool_log: list[dict[str, Any]] = []  # every tool call + result (for debugging and tests)

    def ask(self, user_text: str, max_steps: int = 5) -> str | None:
        """Send one user message, run any tools the model asks for, and return its final text answer."""
        self.history.append(types.Content(role="user", parts=[types.Part(text=user_text)]))
        for _ in range(max_steps):
            response = self._generate()
            self.history.append(response.candidates[0].content)  # keep the model's turn as-is
            calls = response.function_calls or []
            if not calls:  # plain text answer → done
                return response.text

            result_parts = []
            for call in calls:  # the model asked for one or more tools
                args = dict(call.args or {})
                fn = self.tool_functions.get(call.name)
                try:
                    result = fn(**args) if fn else {"error": f"Unknown tool: {call.name}"}
                except Exception as e:  # a bad argument shouldn't crash the chat
                    result = {"error": str(e)}
                self.tool_log.append({"tool": call.name, "args": args, "result": result})
                result_parts.append(types.Part.from_function_response(name=call.name, response={"result": result}))
            self.history.append(types.Content(role="user", parts=result_parts))
        return "Sorry, I couldn't finish that request. Please try again."

    def _generate(self, retries: int = 3) -> types.GenerateContentResponse:
        # Temporary errors are worth retrying after a pause:
        #   429 = too many requests (free-tier limit), 500/503 = server error / model overloaded ("high load")
        temporary = ("429", "500", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE", "overloaded")
        for attempt in range(retries):
            try:
                return self.client.models.generate_content(model=self.model, contents=self.history, config=self.config)
            except Exception as e:
                if any(code in str(e) for code in temporary) and attempt < retries - 1:
                    time.sleep(20 * (attempt + 1))
                    continue
                raise
