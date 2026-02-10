"""Shared OpenAI API call helper for all agents."""
import os
from typing import List, Dict, Any, Optional


def call_openai(
    prompt: str,
    system_message: str = "You are an expert data scientist assistant.",
    model: str = "gpt-4o",
    temperature: float = 0.3,
    max_tokens: int = 1500,
    api_key: Optional[str] = None,
) -> str:
    """Send a prompt to the OpenAI API and return the response text.

    Parameters
    ----------
    prompt : str
        User prompt / question.
    system_message : str
        System-level instruction for the model.
    model : str
        OpenAI model name.
    temperature : float
    max_tokens : int
    api_key : str or None
        Falls back to OPENAI_API_KEY env var if None.

    Returns
    -------
    str
        The model's response text.
    """
    from openai import OpenAI

    key = api_key or os.getenv("OPENAI_API_KEY", "")
    if not key:
        raise RuntimeError("Missing OpenAI API key. Set OPENAI_API_KEY env var or pass api_key.")

    client = OpenAI(api_key=key)
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_message},
            {"role": "user", "content": prompt},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    text = response.choices[0].message.content.strip()
    return text
