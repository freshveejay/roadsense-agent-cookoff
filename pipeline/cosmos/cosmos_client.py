"""Cosmos Reason 2 client — talks to vLLM server via OpenAI-compatible API.

Supports both local Spark endpoint and remote cloud (Nebius/Brev).
Configured via environment variables.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

# Defaults — override via COSMOS_API_URL env var or .env
DEFAULT_API_URL = "http://localhost:8004/v1"
DEFAULT_MODEL = "nvidia/cosmos-reason2-8b"
DEFAULT_TIMEOUT = 300  # 5 minutes for long reasoning


class CosmosClient:
    """Client for Cosmos Reason 2 via OpenAI-compatible vLLM API."""

    def __init__(
        self,
        api_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        timeout: int = DEFAULT_TIMEOUT,
        cache_db: str | None = None,
    ):
        self.api_url = api_url or os.getenv("COSMOS_API_URL", DEFAULT_API_URL)
        self.model = model or os.getenv("COSMOS_MODEL", DEFAULT_MODEL)
        self.api_key = api_key or os.getenv("COSMOS_API_KEY", "")
        self.timeout = timeout
        self._cache = None

        if cache_db:
            from pipeline.cache import PipelineCache

            self._cache = PipelineCache(cache_db)

        # Ensure URL doesn't have trailing slash
        self.api_url = self.api_url.rstrip("/")

        self._client = httpx.Client(
            timeout=httpx.Timeout(timeout, connect=30),
            headers=self._build_headers(),
        )

    def _build_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def health_check(self) -> bool:
        """Check if the Cosmos server is reachable."""
        try:
            resp = self._client.get(f"{self.api_url}/models")
            return resp.status_code == 200
        except Exception as e:
            logger.warning(f"Cosmos health check failed: {e}")
            return False

    def _encode_image(self, image_path: str | Path) -> str:
        """Encode image to base64 for API submission."""
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")

    def _encode_video(self, video_path: str | Path) -> str:
        """Encode video to base64 for API submission."""
        with open(video_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")

    def analyze(
        self,
        system_prompt: str,
        user_prompt: str,
        video_path: str | Path | None = None,
        image_paths: list[str | Path] | None = None,
        temperature: float = 0.2,
        max_tokens: int = 8192,
    ) -> CosmosResponse:
        """Send analysis request to Cosmos Reason 2.

        Args:
            system_prompt: System instructions for Cosmos.
            user_prompt: User message with evidence context.
            video_path: Optional video file to include.
            image_paths: Optional keyframe images to include.
            temperature: Sampling temperature.
            max_tokens: Maximum response tokens.

        Returns:
            CosmosResponse with parsed thinking and answer.
        """
        messages = [{"role": "system", "content": system_prompt}]

        # Build user message content
        content: list[dict[str, Any]] = []

        # Add keyframe images (preferred over raw video for evidence-grounded analysis)
        if image_paths:
            for img_path in image_paths:
                img_b64 = self._encode_image(img_path)
                content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"},
                    }
                )

        # Add text prompt
        content.append({"type": "text", "text": user_prompt})

        messages.append({"role": "user", "content": content})

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        # Check cache before making expensive API call
        cache_key = hashlib.sha256(
            json.dumps(
                {"model": self.model, "system": system_prompt, "user": user_prompt},
                sort_keys=True,
            ).encode()
        ).hexdigest()[:16]

        if self._cache:
            cached = self._cache.get_cosmos_response(cache_key)
            if cached:
                logger.info("Cosmos cache hit — skipping API call")
                raw_text = cached["response"]
                return CosmosResponse.parse(raw_text, 0.0)

        logger.info(f"Sending request to Cosmos ({self.api_url})")
        start = time.time()

        max_retries = 3
        for attempt in range(max_retries):
            try:
                resp = self._client.post(
                    f"{self.api_url}/chat/completions",
                    json=payload,
                )
                resp.raise_for_status()
                break
            except (httpx.HTTPStatusError, httpx.TransportError) as e:
                if attempt < max_retries - 1:
                    wait = 2 ** (attempt + 1)
                    logger.warning(
                        f"Cosmos request failed (attempt {attempt + 1}/{max_retries}): {e}. "
                        f"Retrying in {wait}s..."
                    )
                    time.sleep(wait)
                else:
                    raise

        elapsed = time.time() - start
        logger.info(f"Cosmos responded in {elapsed:.1f}s")

        data = resp.json()
        try:
            raw_text = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as e:
            logger.error(f"Malformed Cosmos response: {e}")
            logger.debug(f"Response body: {json.dumps(data)[:500]}")
            raw_text = json.dumps(data) if isinstance(data, dict) else str(data)

        response = CosmosResponse.parse(raw_text, elapsed)

        if self._cache:
            self._cache.set_cosmos_response(cache_key, raw_text, response.thinking)
            logger.info("Cosmos response cached")

        return response

    def close(self):
        self._client.close()
        if self._cache:
            self._cache.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class CosmosResponse:
    """Parsed response from Cosmos Reason 2 with <think>/<answer> blocks."""

    def __init__(
        self,
        raw: str,
        thinking: str,
        answer: str,
        answer_json: dict | None,
        elapsed_seconds: float,
    ):
        self.raw = raw
        self.thinking = thinking
        self.answer = answer
        self.answer_json = answer_json
        self.elapsed_seconds = elapsed_seconds

    @classmethod
    def parse(cls, raw: str, elapsed: float = 0.0) -> CosmosResponse:
        """Parse Cosmos response into thinking and answer blocks."""
        import re

        thinking = ""
        answer = raw

        # Extract <think> block(s) — take the last/longest one
        think_matches = re.findall(r"<think>(.*?)</think>", raw, re.DOTALL)
        if think_matches:
            thinking = max(think_matches, key=len).strip()

        # Extract <answer> block — take the last one
        answer_matches = re.findall(r"<answer>(.*?)</answer>", raw, re.DOTALL)
        if answer_matches:
            answer = answer_matches[-1].strip()

        # Clean any nested think tags that leaked inside the answer
        answer = re.sub(r"<think>.*?</think>", "", answer, flags=re.DOTALL).strip()
        answer = re.sub(r"</?think>", "", answer).strip()
        answer = re.sub(r"</?answer>", "", answer).strip()

        # Try to parse answer as JSON
        answer_json = _extract_json(answer)

        return cls(
            raw=raw,
            thinking=thinking,
            answer=answer,
            answer_json=answer_json,
            elapsed_seconds=elapsed,
        )


def _extract_json(text: str) -> dict | None:
    """Try multiple strategies to extract JSON from text."""
    # Strategy 1: Direct parse
    try:
        return json.loads(text)
    except (json.JSONDecodeError, ValueError):
        pass

    # Strategy 2: Extract from ```json code block
    if "```json" in text:
        try:
            json_start = text.index("```json") + 7
            json_end = text.index("```", json_start)
            return json.loads(text[json_start:json_end].strip())
        except (json.JSONDecodeError, ValueError):
            pass

    # Strategy 3: Extract from ``` code block
    if "```" in text:
        try:
            json_start = text.index("```") + 3
            json_end = text.index("```", json_start)
            return json.loads(text[json_start:json_end].strip())
        except (json.JSONDecodeError, ValueError):
            pass

    # Strategy 4: Find first { ... } block
    brace_start = text.find("{")
    if brace_start >= 0:
        # Find matching closing brace
        depth = 0
        for i in range(brace_start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[brace_start : i + 1])
                    except (json.JSONDecodeError, ValueError):
                        break

    return None
