"""
Thin wrapper around the Groq API.

Model routing philosophy (worth mentioning on a resume):
- Llama 3.1 8B  -> cheap/fast structured tasks (cleaning-plan JSON, chart-type picks)
- Llama 3.3 70B -> tasks where reasoning/writing quality matters
                   (natural-language Q&A, report narrative, quality-score rationale)
"""

import os
import json
from groq import Groq

FAST_MODEL = "llama-3.1-8b-instant"
QUALITY_MODEL = "llama-3.3-70b-versatile"


def _get_client() -> Groq:
    api_key = os.environ.get("GROQ_API_KEY") or _get_streamlit_secret()
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY not found. Set it in .streamlit/secrets.toml locally, "
            "or in the Streamlit Community Cloud 'Secrets' settings when deployed."
        )
    return Groq(api_key=api_key)


def _get_streamlit_secret():
    try:
        import streamlit as st
        return st.secrets.get("GROQ_API_KEY")
    except Exception:
        return None


def call_llm(prompt: str, system: str = "", use_quality_model: bool = False,
             json_mode: bool = False, temperature: float = 0.2) -> str:
    """
    Send a single-turn prompt to Groq and return the text response.

    json_mode=True asks the model to return ONLY valid JSON (no markdown fences,
    no preamble) -- use this for anything the app needs to parse programmatically
    (cleaning plans, chart specs).
    """
    client = _get_client()
    model = QUALITY_MODEL if use_quality_model else FAST_MODEL

    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    if json_mode:
        messages.append({
            "role": "system",
            "content": "Respond with ONLY valid JSON. No markdown fences, no preamble, no explanation text."
        })
    messages.append({"role": "user", "content": prompt})

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=2000,
    )
    return response.choices[0].message.content


def call_llm_json(prompt: str, system: str = "", use_quality_model: bool = False) -> dict | list:
    """Same as call_llm but parses the result as JSON, with a cleanup fallback."""
    raw = call_llm(prompt, system=system, use_quality_model=use_quality_model, json_mode=True)
    cleaned = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as e:
        raise ValueError(f"LLM did not return valid JSON. Raw output:\n{raw}") from e
