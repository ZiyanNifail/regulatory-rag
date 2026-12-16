"""Claude generation client (Anthropic SDK) plus an offline echo model for tests and demos."""
from __future__ import annotations

from collections.abc import Iterator
from typing import Protocol

from .config import Settings

FALLBACK_BETA = "server-side-fallback-2026-07-01"
REFUSAL_TEXT = "I can't help with that request. Try rephrasing your question."


class LLM(Protocol):
    def complete(self, system: str, messages: list[dict], max_tokens: int | None = None) -> str: ...

    def stream(self, system: str, messages: list[dict], max_tokens: int | None = None) -> Iterator[str]: ...


class ClaudeLLM:
    def __init__(self, settings: Settings) -> None:
        import anthropic

        # With no explicit key the SDK resolves ANTHROPIC_API_KEY / an `ant auth login` profile.
        self.client = anthropic.Anthropic(api_key=settings.anthropic_api_key) if settings.anthropic_api_key \
            else anthropic.Anthropic()
        self.model = settings.claude_model
        self.effort = settings.claude_effort
        self.max_tokens = settings.max_answer_tokens
        self.fallbacks = settings.claude_fallbacks

    def _params(self, system: str, messages: list[dict], max_tokens: int | None) -> dict:
        params = dict(model=self.model, max_tokens=max_tokens or self.max_tokens, system=system,
                      messages=messages, output_config={"effort": self.effort})
        if self.fallbacks == "default":
            params.update(betas=[FALLBACK_BETA], fallbacks="default")
        return params

    def _api(self):
        return self.client.beta.messages if self.fallbacks == "default" else self.client.messages

    def complete(self, system: str, messages: list[dict], max_tokens: int | None = None) -> str:
        resp = self._api().create(**self._params(system, messages, max_tokens))
        if resp.stop_reason == "refusal":
            return REFUSAL_TEXT
        return "".join(block.text for block in resp.content if block.type == "text").strip()

    def stream(self, system: str, messages: list[dict], max_tokens: int | None = None) -> Iterator[str]:
        with self._api().stream(**self._params(system, messages, max_tokens)) as stream:
            yield from stream.text_stream
            if stream.get_final_message().stop_reason == "refusal":
                yield "\n\n" + REFUSAL_TEXT


class EchoLLM:
    """Deterministic stand-in: quotes the first source. Lets the app run with no API key."""

    def complete(self, system: str, messages: list[dict], max_tokens: int | None = None) -> str:
        content = messages[-1]["content"]
        text = content if isinstance(content, str) else str(content)
        marker = '<source id="1"'
        if marker in text:
            body = text.split(marker, 1)[1].split(">", 1)[1].split("</source>", 1)[0].strip()
            return f"(offline echo mode) The top source says: {body[:400]} [1]"
        return "(offline echo mode) I couldn't find anything relevant in the indexed documents."

    def stream(self, system: str, messages: list[dict], max_tokens: int | None = None) -> Iterator[str]:
        for word in self.complete(system, messages, max_tokens).split(" "):
            yield word + " "


def build_llm(settings: Settings) -> LLM:
    return EchoLLM() if settings.llm_provider == "echo" else ClaudeLLM(settings)
