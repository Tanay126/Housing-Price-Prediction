"""Gemini API helpers for chat and rough price estimates (no ML model required)."""
from __future__ import annotations

import os
from typing import Any

import requests

# Read from env/.env (do not hardcode secrets in git).
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_BASE = "https://generativelanguage.googleapis.com"
# Current stable model (gemini-2.0-flash is deprecated for new users)
GEMINI_MODEL = "gemini-2.5-flash"


def _call_gemini(api_key: str, contents: list[dict], system_instruction: str | None = None) -> str:
    url = f"{GEMINI_BASE}/v1beta/models/{GEMINI_MODEL}:generateContent"
    headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}
    payload: dict[str, Any] = {
        "contents": contents,
        "generationConfig": {"temperature": 0.4, "maxOutputTokens": 1024},
    }
    if system_instruction:
        payload["systemInstruction"] = {"parts": [{"text": system_instruction}]}
    resp = requests.post(url, headers=headers, json=payload, timeout=30)
    if resp.status_code >= 400:
        raise RuntimeError(f"Gemini API error ({resp.status_code}): {resp.text[:500]}")
    data = resp.json()
    try:
        return data["candidates"][0]["content"]["parts"][0]["text"].strip()
    except (KeyError, IndexError, TypeError) as e:
        raise RuntimeError(f"Unexpected Gemini response: {data}") from e


def gemini_chat(api_key: str, user_message: str, history: list[dict] | None = None) -> str:
    """Send a user message to Gemini and return the model reply. Optional chat history."""
    history = history or []
    parts: list[dict] = []
    for m in history:
        role = "user" if m.get("role") == "user" else "model"
        parts.append({"role": role, "parts": [{"text": m.get("content", "")}]})
    parts.append({"role": "user", "parts": [{"text": user_message}]})
    contents = [{"role": p["role"], "parts": p["parts"]} for p in parts]
    sys = (
        "You are a friendly real estate and housing market expert. "
        "Answer questions about home prices, neighborhoods, what affects value, and buying/selling. "
        "Be concise and helpful. Use bullet points when listing factors."
    )
    return _call_gemini(api_key, contents, system_instruction=sys)


def gemini_rough_estimate(
    api_key: str,
    beds: int,
    baths: float,
    sqft: float,
    location: str,
) -> str:
    """Get a rough price range and short explanation from Gemini (no ML model)."""
    user = (
        f"Give a rough US home price estimate for: {beds} bed(s), {baths} bath(s), "
        f"{sqft:.0f} sq ft, location: {location or 'unknown'}. "
        "Reply with: (1) one short sentence with a price range (e.g. '$400K–$550K'), "
        "and (2) 2–3 bullet points on what drives the estimate. Keep it under 150 words."
    )
    sys = (
        "You are a real estate analyst. Give plausible US market estimates. "
        "Be concise. Do not mention that you are an AI."
    )
    contents = [{"role": "user", "parts": [{"text": user}]}]
    return _call_gemini(api_key, contents, system_instruction=sys)
