from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import requests


@dataclass(frozen=True)
class LLMGovernanceConfig:
    provider: Literal["ollama_local", "gemini", "openai_compatible"]
    api_base_url: str
    model: str
    api_key: str | None = None
    timeout_s: float = 20.0


def generate_governance_note(
    *,
    config: LLMGovernanceConfig,
    model_type: str,
    feature_values: dict[str, float],
    predicted_price: float,
) -> str:
    """
    Generate an LLM "governance layer" note (explainability + risk flags + policy warning).
    """

    beds = feature_values.get("beds")
    baths = feature_values.get("baths")
    sqft = feature_values.get("size") or feature_values.get("sqft_living")
    location = feature_values.get("zip_code") or feature_values.get("city") or "Unknown"

    def fmt(v: Any) -> str:
        if v is None:
            return "N/A"
        try:
            if isinstance(v, (int, float)):
                return f"{v:.0f}"
        except Exception:
            pass
        return str(v)

    scenario_header = (
        "Example Scenario\n"
        "Input house:\n"
        f"Bedrooms: {fmt(beds)}\n"
        f"Bathrooms: {fmt(baths)}\n"
        f"Sqft Living: {fmt(sqft)}\n"
        f"Location: {fmt(location)}\n"
        "\n"
        "Model predicts:\n"
        f"Predicted Price = ${predicted_price:,.0f}\n"
    )

    sys = (
        "You are a governance assistant for a house price ML model. "
        "Your job is to spot suspicious or noteworthy patterns, not to change the prediction. "
        "Do not claim to know the true causal drivers. Do not fabricate training data. "
        "Avoid mentioning any protected class or sensitive trait. "
        "Be concrete, concise, and policy-oriented."
    )

    user = (
        "You are given the following scenario text (do not rewrite it):\n\n"
        f"{scenario_header}\n"
        "Based on this, write 2–4 very short bullet points that complete the line "
        "'This is suspicious because:' explaining why this combination of inputs and price "
        "might be surprising or risky. If nothing seems odd, write bullets that say it "
        "looks broadly consistent instead.\n\n"
        "Important:\n"
        "- Respond ONLY with the bullet list lines, each starting with '- '.\n"
        "- Do NOT repeat the scenario header, price line, or the final sentence.\n"
        "- Focus on simple, human-readable reasons (e.g. '1 bedroom but 5000 sqft').\n"
    )

    if config.provider == "ollama_local":
        # Ollama local server:
        # POST {api_base_url}/api/generate
        url = config.api_base_url.rstrip("/") + "/api/generate"
        payload: dict[str, Any] = {
            "model": config.model,
            "prompt": f"{sys}\n\n{user}",
            "stream": False,
            "options": {"temperature": 0.2},
        }
        resp = requests.post(url, json=payload, timeout=config.timeout_s)
    elif config.provider == "gemini":
        # Gemini API (Google AI for Developers) generateContent:
        # POST {api_base_url}/v1beta/models/{model}:generateContent
        if not config.api_key:
            raise RuntimeError("Missing Gemini API key.")
        url = config.api_base_url.rstrip("/") + f"/v1beta/models/{config.model}:generateContent"
        headers = {
            "x-goog-api-key": config.api_key,
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": sys}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"temperature": 0.2, "maxOutputTokens": 350},
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=config.timeout_s)
    else:
        # OpenAI-compatible Chat Completions:
        # POST {api_base_url}/v1/chat/completions
        if not config.api_key:
            raise RuntimeError("Missing OpenAI-compatible API key.")
        url = config.api_base_url.rstrip("/") + "/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {config.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": config.model,
            "messages": [
                {"role": "system", "content": sys},
                {"role": "user", "content": user},
            ],
            "temperature": 0.2,
            "max_tokens": 350,
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=config.timeout_s)

    if resp.status_code >= 400:
        raise RuntimeError(f"LLM request failed ({resp.status_code}): {resp.text[:400]}")

    data = resp.json()
    if config.provider == "ollama_local":
        try:
            content = data["response"]
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(f"Unexpected Ollama response shape: {data}") from e
    elif config.provider == "gemini":
        try:
            content = data["candidates"][0]["content"]["parts"][0]["text"]
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(f"Unexpected Gemini response shape: {data}") from e
    else:
        try:
            content = data["choices"][0]["message"]["content"]
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(f"Unexpected OpenAI-compatible response shape: {data}") from e

    if not isinstance(content, str) or not content.strip():
        raise RuntimeError("LLM returned empty content.")

    bullets = content.strip()
    return (
        f"{scenario_header}\n"
        "This is suspicious because:\n"
        f"{bullets}\n\n"
        "The LLM governance layer detects this inconsistency."
    )

