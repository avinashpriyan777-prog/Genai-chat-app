"""LLM API client with history management, structured responses, retries, and cost tracking."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


# Approximate per-1M token pricing (USD) for cost awareness
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-pro": (1.25, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "demo-local": (0.00, 0.00),
}


@dataclass
class ChatConfig:
    provider: str = "demo"  # "gemini", "openai", or "demo"
    model: str = "gemini-2.5-flash"
    system_instruction: str = "You are a helpful, concise Generative AI assistant."
    temperature: float = 0.4
    top_p: float = 0.95
    max_output_tokens: int = 512
    max_history_turns: int = 8
    structured_json: bool = False
    budget_limit_usd: float = 0.50


@dataclass
class UsageTracker:
    input_tokens: int = 0
    output_tokens: int = 0
    total_cost_usd: float = 0.0
    requests: int = 0

    def record(self, model: str, in_tok: int, out_tok: int) -> float:
        in_rate, out_rate = MODEL_PRICING_PER_1M.get(model, (0.20, 0.80))
        cost = (in_tok / 1_000_000) * in_rate + (out_tok / 1_000_000) * out_rate
        self.input_tokens += in_tok
        self.output_tokens += out_tok
        self.total_cost_usd += cost
        self.requests += 1
        return cost


class BudgetExceededError(RuntimeError):
    """Raised when estimated session API spend reaches the configured cap."""


def estimate_tokens(text: str) -> int:
    """Fast heuristic token count (~4 chars per token) for pre-flight budget & window checks."""
    return max(1, (len(text) + 3) // 4)


def trim_history(messages: list[dict[str, str]], max_turns: int) -> list[dict[str, str]]:
    """Keep only the most recent `max_turns` user/assistant pairs to optimize token usage."""
    max_msgs = max(2, max_turns * 2)
    return messages[-max_msgs:]


def _build_demo_reply(user_message: str, cfg: ChatConfig, history: list[dict[str, str]]) -> str:
    if cfg.structured_json:
        payload = {
            "answer": f"Processed your request in Demo Mode ({len(history)} prior messages in context).",
            "key_points": [
                f"Active system role: {cfg.system_instruction[:60]}",
                f"Parameters: temp={cfg.temperature}, top_p={cfg.top_p}, max_tokens={cfg.max_output_tokens}",
                f"Echoed prompt focus: {user_message[:80]}",
            ],
            "confidence": "high",
        }
        return json.dumps(payload, indent=2)
    return (
        f"**[Demo Mode | {cfg.model} | temp={cfg.temperature}]**\n\n"
        f"I received your message: *\"{user_message}\"*\n\n"
        f"- Context window turns retained: **{len(history) // 2}**\n"
        f"- Custom instruction active: `{cfg.system_instruction[:75]}`\n\n"
        "Add a `GEMINI_API_KEY` or `OPENAI_API_KEY` in `.env` or the sidebar to switch to live LLM inference."
    )


def send_chat_message(
    user_message: str,
    history: list[dict[str, str]],
    cfg: ChatConfig,
    tracker: UsageTracker,
    api_key_override: str = "",
    max_retries: int = 2,
) -> dict[str, Any]:
    """Send a multi-turn chat request with parameter optimization, retries, and cost tracking."""
    if not user_message.strip():
        raise ValueError("User message cannot be empty.")

    if tracker.total_cost_usd >= cfg.budget_limit_usd and cfg.provider != "demo":
        raise BudgetExceededError(
            f"Session budget limit (${cfg.budget_limit_usd:.4f}) reached. Reset session or raise budget."
        )

    trimmed = trim_history(history, cfg.max_history_turns)
    system_prompt = cfg.system_instruction
    if cfg.structured_json:
        system_prompt += (
            "\nRespond strictly with valid JSON containing keys: "
            "\"answer\" (string), \"key_points\" (array of strings), \"confidence\" (low/medium/high)."
        )

    last_error: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            start = time.time()
            if cfg.provider == "gemini":
                key = api_key_override.strip() or os.getenv("GEMINI_API_KEY", "").strip()
                if not key:
                    raise ValueError("Missing GEMINI_API_KEY. Set it in .env or the sidebar.")
                from google import genai
                from google.genai import types

                client = genai.Client(api_key=key)
                formatted_turns = [
                    types.Content(
                        role="model" if m["role"] == "assistant" else "user",
                        parts=[types.Part.from_text(text=m["content"])],
                    )
                    for m in trimmed
                ]
                formatted_turns.append(
                    types.Content(role="user", parts=[types.Part.from_text(text=user_message)])
                )
                gen_cfg = types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=cfg.temperature,
                    top_p=cfg.top_p,
                    max_output_tokens=cfg.max_output_tokens,
                    response_mime_type="application/json" if cfg.structured_json else "text/plain",
                )
                resp = client.models.generate_content(
                    model=cfg.model,
                    contents=formatted_turns,
                    config=gen_cfg,
                )
                reply_text = resp.text or ""
                usage = getattr(resp, "usage_metadata", None)
                in_tok = getattr(usage, "prompt_token_count", None) or estimate_tokens(system_prompt + user_message)
                out_tok = getattr(usage, "candidates_token_count", None) or estimate_tokens(reply_text)

            elif cfg.provider == "openai":
                key = api_key_override.strip() or os.getenv("OPENAI_API_KEY", "").strip()
                if not key:
                    raise ValueError("Missing OPENAI_API_KEY. Set it in .env or the sidebar.")
                from openai import OpenAI

                client = OpenAI(api_key=key)
                messages = [{"role": "system", "content": system_prompt}, *trimmed, {"role": "user", "content": user_message}]
                kwargs: dict[str, Any] = {
                    "model": cfg.model,
                    "messages": messages,
                    "temperature": cfg.temperature,
                    "top_p": cfg.top_p,
                    "max_tokens": cfg.max_output_tokens,
                }
                if cfg.structured_json:
                    kwargs["response_format"] = {"type": "json_object"}
                resp = client.chat.completions.create(**kwargs)
                reply_text = resp.choices[0].message.content or ""
                in_tok = resp.usage.prompt_tokens if resp.usage else estimate_tokens(system_prompt + user_message)
                out_tok = resp.usage.completion_tokens if resp.usage else estimate_tokens(reply_text)

            else:
                reply_text = _build_demo_reply(user_message, cfg, trimmed)
                in_tok = estimate_tokens(system_prompt + "".join(m["content"] for m in trimmed) + user_message)
                out_tok = estimate_tokens(reply_text)

            if cfg.structured_json:
                # Validate structured JSON response
                parsed = json.loads(reply_text)
                reply_text = json.dumps(parsed, indent=2)

            cost = tracker.record(
                "demo-local" if cfg.provider == "demo" else cfg.model,
                in_tok,
                out_tok,
            )
            return {
                "reply": reply_text,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "cost_usd": cost,
                "latency_ms": round((time.time() - start) * 1000, 1),
            }

        except (ValueError, BudgetExceededError):
            raise
        except Exception as exc:
            last_error = exc
            if attempt < max_retries:
                time.sleep(1.5 * (2 ** attempt))
            else:
                raise RuntimeError(f"LLM API request failed after {max_retries + 1} attempts: {exc}") from exc

    raise RuntimeError(str(last_error))
