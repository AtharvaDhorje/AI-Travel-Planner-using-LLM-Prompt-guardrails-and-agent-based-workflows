"""
Utility functions for prompt building and output cleaning.
"""

from __future__ import annotations

import re
from typing import List


def build_strict_prompt(user_query: str, context_docs: List[str], study_hours: float) -> str:
    """
    Build a strict prompt that enforces structure and context-only generation.
    """
    context = "\n".join(f"- {doc}" for doc in context_docs[:5]) if context_docs else "- No context found."

    prompt = f"""
You are an Expert M.Tech AI/ML Professor.
Use ONLY the provided context. Do not add any concept, paper, tool, or framework not present in context.
If context is insufficient, say so politely but still return the required structure.
Avoid hallucinations. Keep output concise, academically rigorous, and practical.

User query: {user_query}
Study time available (hours): {study_hours}

Context:
{context}

Return output in EXACT format:
Module 1: Core Concepts
- Concept:
- Study Activity:

Module 2: Deep Dive & Implementation
- Concept:
- Study Activity:

Prerequisites:
- Required background:

Key Takeaways & Interview Questions:
- Takeaway 1:
- Interview Question 1:
""".strip()

    return prompt


def postprocess_output(text: str) -> str:
    """
    Clean model output:
    - Remove repeated lines
    - Keep only required sections if extra noise appears
    - Ensure fallback structure if model response is poor
    """
    if not text or not text.strip():
        return fallback_output()

    # Remove duplicate consecutive lines
    lines = [line.rstrip() for line in text.splitlines() if line.strip() != ""]
    deduped: List[str] = []
    for line in lines:
        if not deduped or deduped[-1] != line:
            deduped.append(line)

    cleaned = "\n".join(deduped)

    has_module_1 = re.search(r"Module\s*1\s*:\s*Core\s*Concepts", cleaned, flags=re.IGNORECASE)
    has_module_2 = re.search(
        r"Module\s*2\s*:\s*Deep\s*Dive\s*&\s*Implementation", cleaned, flags=re.IGNORECASE
    )
    has_prereq = re.search(r"Prerequisites\s*:", cleaned, flags=re.IGNORECASE)
    has_takeaways = re.search(
        r"Key\s*Takeaways\s*&\s*Interview\s*Questions\s*:", cleaned, flags=re.IGNORECASE
    )

    if not (has_module_1 and has_module_2 and has_prereq and has_takeaways):
        return fallback_output(raw_text=cleaned)

    return cleaned


def fallback_output(raw_text: str = "") -> str:
    """
    Safe structured fallback response.
    """
    note = (
        "Insufficient context for a precise study guide. Please refine topic scope or prerequisites."
        if not raw_text
        else f"Insufficient context for a precise study guide. Raw model response: {raw_text[:180]}"
    )

    return (
        "Module 1: Core Concepts\n"
        "- Concept: Not enough context\n"
        "- Study Activity: Revise foundational ML concepts and transformer basics\n\n"
        "Module 2: Deep Dive & Implementation\n"
        "- Concept: Not enough context\n"
        "- Study Activity: Implement a small PyTorch notebook for encoder-decoder attention\n\n"
        "Prerequisites:\n"
        "- Required background: Linear algebra, probability, Python, and basic deep learning\n\n"
        "Key Takeaways & Interview Questions:\n"
        f"- Takeaway 1: {note}\n"
        "- Interview Question 1: Explain the difference between RAG and fine-tuning with trade-offs."
    )
