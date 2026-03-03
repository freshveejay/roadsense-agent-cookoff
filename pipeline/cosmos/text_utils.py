"""Shared text utilities for Cosmos response processing."""

from __future__ import annotations

import re


# Phrases that indicate the model leaked its reasoning process into output fields
REASONING_LEAK_PREFIXES = (
    "okay, let's",
    "okay, let me",
    "let's break this down",
    "let's see",
    "let's analyze",
    "let me think",
    "let me analyze",
    "first, i need",
    "first, let's",
    "wait,",
    "hmm,",
    "so,",
    "alright,",
    "now,",
)


def strip_think_tags(text: str) -> str:
    """Remove <think>...</think> and <answer>...</answer> XML tags from text."""
    if not text:
        return text
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"</?answer>", "", text)
    text = re.sub(r"</?think>", "", text)
    return text.strip()


def clean_reasoning_leakage(text: str, max_length: int = 500) -> str:
    """Clean leaked chain-of-thought reasoning from output text.

    Instead of replacing the entire text with a generic fallback,
    attempts to extract useful content by skipping reasoning sentences.
    """
    if not text:
        return text

    text = strip_think_tags(text)
    if not text:
        return text

    lower = text.lower().strip()

    # If the text starts with a reasoning prefix, try to salvage useful content
    if any(lower.startswith(prefix) for prefix in REASONING_LEAK_PREFIXES):
        # Split into sentences and keep non-reasoning ones
        sentences = re.split(r"(?<=[.!?])\s+", text)
        clean_sentences = []
        for sentence in sentences:
            s_lower = sentence.lower().strip()
            if any(s_lower.startswith(p) for p in REASONING_LEAK_PREFIXES):
                continue
            # Skip sentences that look like internal reasoning
            if re.match(r"^(so |now |next |then |this means |therefore )", s_lower):
                continue
            clean_sentences.append(sentence)

        text = " ".join(clean_sentences).strip()

    # Truncate at max_length at sentence boundary
    if len(text) > max_length:
        truncated = text[:max_length]
        last_period = truncated.rfind(".")
        if last_period > max_length // 3:
            text = truncated[: last_period + 1]
        else:
            text = truncated.rstrip() + "..."

    return text
