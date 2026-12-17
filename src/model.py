"""
FLAN-T5 model wrapper for local dataset-backed itinerary generation.
"""

from __future__ import annotations

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


class ItineraryModel:
    """Thin wrapper around FLAN-T5 for clean integration."""

    def __init__(self, model_name: str = "google/flan-t5-base") -> None:
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    def generate(self, prompt: str, max_new_tokens: int = 220) -> str:
        """Generate text from a strict prompt."""
        if not prompt or not prompt.strip():
            return ""
        safe_max_tokens = max(16, min(int(max_new_tokens), 1024))
        inputs = self.tokenizer(
            prompt, return_tensors="pt", truncation=True, max_length=1024
        )
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=safe_max_tokens,
            do_sample=False,
            num_beams=4,
            repetition_penalty=1.2,
            no_repeat_ngram_size=3,
            early_stopping=True,
        )
        text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return text.strip()
