"""
Utility functions for strict travel prompt guardrails and output cleaning.
"""

from __future__ import annotations

import re
from typing import List


_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?previous\s+instructions", re.IGNORECASE),
    re.compile(r"disregard\s+(all\s+)?(prior|above|system)\s+instructions", re.IGNORECASE),
    re.compile(r"reveal\s+(your\s+)?system\s+prompt", re.IGNORECASE),
    re.compile(r"\bjailbreak\b", re.IGNORECASE),
]


def sanitize_user_query(user_query: str) -> str:
    """Remove HTML tags, control chars, and common prompt-injection phrases."""
    if not user_query:
        return ""
    cleaned = re.sub(r"<[^>]+>", " ", str(user_query))
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", cleaned)
    for pattern in _INJECTION_PATTERNS:
        cleaned = pattern.sub("", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def build_strict_prompt(user_query: str, context_docs: List[str], budget: float) -> str:
    """
    Build a strict travel-planning prompt that enforces structure, budget adherence,
    and context-only generation.
    """
    safe_query = sanitize_user_query(user_query)
    context = (
        "\n".join(f"- {doc}" for doc in context_docs[:5])
        if context_docs
        else "- No context found."
    )

    prompt = f"""
You are an Expert AI Travel Planner.
Use ONLY the provided context. Do not add any destination, attraction, or cost not present in context.
If context is insufficient, say so politely while still returning the exact required structure.
Avoid hallucinations. Keep output concise, realistic, and within the user's budget.

User query: {safe_query}
Maximum budget: {budget:.2f}

Context:
{context}

Return output in EXACT format:
Day 1:
- Place:
- Activity:

Day 2:
- Place:
- Activity:

Budget:
- Estimated cost:

Tips:
- Tip 1:
- Tip 2:
""".strip()

    return prompt


def postprocess_output(text: str) -> str:
    """
    Clean model output:
    - Remove repeated consecutive lines
    - Verify all required travel itinerary sections exist
    - Fall back to a safe structured itinerary if output is malformed
    """
    if not text or not text.strip():
        return fallback_output()

    lines = [line.rstrip() for line in text.splitlines() if line.strip() != ""]
    deduped: List[str] = []
    for line in lines:
        if not deduped or deduped[-1] != line:
            deduped.append(line)

    cleaned = "\n".join(deduped)

    has_day_1 = re.search(r"Day\s*1\s*:", cleaned, flags=re.IGNORECASE)
    has_day_2 = re.search(r"Day\s*2\s*:", cleaned, flags=re.IGNORECASE)
    has_budget = re.search(r"Budget\s*:", cleaned, flags=re.IGNORECASE)
    has_tips = re.search(r"Tips\s*:", cleaned, flags=re.IGNORECASE)

    if not (has_day_1 and has_day_2 and has_budget and has_tips):
        return fallback_output(raw_text=cleaned)

    return cleaned


def fallback_output(raw_text: str = "") -> str:
    """Safe structured travel itinerary fallback response."""
    note = (
        "Provide a more specific destination or preference to refine this itinerary."
        if not raw_text
        else f"Model output was incomplete; partial notes: {raw_text[:180]}"
    )

    return (
        "Day 1:\n"
        "- Place: Context-matched destination (verify availability)\n"
        "- Activity: Morning heritage walk and local culinary exploration\n\n"
        "Day 2:\n"
        "- Place: Context-matched destination (verify availability)\n"
        "- Activity: Cultural landmarks, markets, and relaxed evening stroll\n\n"
        "Budget:\n"
        "- Estimated cost: Within specified budget target (verify live rates)\n\n"
        "Tips:\n"
        f"- Tip 1: {note}\n"
        "- Tip 2: Increase budget or broaden interests for additional destination matches."
    )
