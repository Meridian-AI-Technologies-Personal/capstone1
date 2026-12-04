"""OpenAI chat client with structured output, retries and a fallback model."""

from __future__ import annotations

import json
import logging

import openai
from langsmith import get_current_run_tree, traceable
from tenacity import Retrying, retry_if_exception_type, stop_after_attempt, wait_exponential

from app.llm.port import LLMClient, LLMError, LLMReply

log = logging.getLogger(__name__)

# Worth trying again: the same request may succeed a moment later. APITimeoutError is a subclass of
# APIConnectionError. Bad requests and authentication errors are not retried.
RETRYABLE = (openai.RateLimitError, openai.APIConnectionError, openai.InternalServerError)
# Reasoning models reject a temperature setting.
NO_TEMPERATURE_PREFIXES = ("gpt-5", "gpt-6", "o1", "o3", "o4")
MAX_OUTPUT_TOKENS = 900


class OpenAIChatClient:
    def __init__(
        self,
        api_key: str = "",
        model: str = "",
        *,
        client: object | None = None,
        max_attempts: int = 3,
        wait: object | None = None,
        timeout: float = 20.0,
        meter: object | None = None,
    ) -> None:
        """`client` and `wait` exist for tests (a fake client, and no sleeping between retries).
        `meter` counts tokens and refuses calls once the daily limit is reached."""
        if not model:
            raise ValueError("a model name is required")
        self.model = model
        self._api_key = api_key
        self._client = client
        self._timeout = timeout
        self._meter = meter
        self._retrying = Retrying(
            stop=stop_after_attempt(max_attempts),
            wait=wait if wait is not None else wait_exponential(multiplier=1, min=1, max=8),
            retry=retry_if_exception_type(RETRYABLE),
            reraise=True,
        )

    def _get_client(self) -> object:
        if self._client is None:
            if not self._api_key:
                raise LLMError("OPENAI_API_KEY is not set. Add it to your .env file.")
            # max_retries=0: we retry ourselves, so attempts are bounded and visible.
            self._client = openai.OpenAI(
                api_key=self._api_key, max_retries=0, timeout=self._timeout
            )
        return self._client

    @traceable(run_type="llm", name="llm")
    def complete_json(self, system: str, user: str, schema_name: str, schema: dict) -> LLMReply:
        request = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": schema_name, "strict": True, "schema": schema},
            },
            "max_completion_tokens": MAX_OUTPUT_TOKENS,
        }
        if not self.model.startswith(NO_TEMPERATURE_PREFIXES):
            request["temperature"] = 0

        if self._meter is not None and self._meter.exhausted():
            raise LLMError("the daily token limit has been reached")
        client = self._get_client()
        try:
            response = self._retrying(lambda: client.chat.completions.create(**request))
        except openai.OpenAIError as error:
            # Only the error type: provider messages can echo request details.
            raise LLMError(f"{self.model} request failed ({type(error).__name__})") from error
        self._record_usage(response, schema_name)
        return LLMReply(data=self._parse(response), model=self.model)

    def _record_usage(self, response: object, step: str = "") -> None:
        """Count the tokens, and add them to the trace when one is being recorded."""
        usage = getattr(response, "usage", None)
        prompt = getattr(usage, "prompt_tokens", 0) or 0
        completion = getattr(usage, "completion_tokens", 0) or 0
        details = getattr(usage, "prompt_tokens_details", None)
        cached = getattr(details, "cached_tokens", 0) or 0
        if self._meter is not None and usage is not None:
            self._meter.record(self.model, step, prompt, cached, completion)
        if not (run := get_current_run_tree()):
            return
        metadata = {"ls_provider": "openai", "ls_model_name": self.model}
        if usage is not None:
            metadata["usage_metadata"] = {
                "input_tokens": prompt,
                "output_tokens": completion,
                "total_tokens": getattr(usage, "total_tokens", prompt + completion),
            }
        run.add_metadata(metadata)

    def _parse(self, response: object) -> dict:
        try:
            choice = response.choices[0]
            finish, message = choice.finish_reason, choice.message
        except (AttributeError, IndexError, TypeError) as error:
            raise LLMError(f"{self.model} returned an unexpected response shape") from error
        if getattr(message, "refusal", None):
            raise LLMError(f"{self.model} refused to answer")
        if finish != "stop":
            raise LLMError(f"{self.model} did not finish its reply (finish_reason={finish})")
        try:
            data = json.loads(message.content or "")
        except json.JSONDecodeError as error:
            raise LLMError(f"{self.model} did not return valid JSON") from error
        if not isinstance(data, dict):
            raise LLMError(f"{self.model} returned JSON that is not an object")
        return data


class FallbackLLMClient:
    """Try each client in order; the first usable reply wins."""

    def __init__(self, *clients: LLMClient) -> None:
        if not clients:
            raise ValueError("at least one client is required")
        self._clients = clients

    def complete_json(self, system: str, user: str, schema_name: str, schema: dict) -> LLMReply:
        failures: list[str] = []
        for client in self._clients:
            try:
                return client.complete_json(system, user, schema_name, schema)
            except LLMError as error:
                log.warning("LLM attempt failed: %s", error)
                failures.append(str(error))
        raise LLMError("every model failed: " + "; ".join(failures))
