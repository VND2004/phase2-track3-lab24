import os
import re
import time
from typing import Tuple

from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()


class OutputGuard:
    def __init__(self, model: str | None = None):
        api_key = os.getenv("NVIDIA_API_KEY")
        base_url = os.getenv("NVIDIA_BASE_URL")
        self.model = model or os.getenv("LLAMA_GUARD_MODEL", "meta/llama-guard-3-8b")
        self.client = OpenAI(api_key=api_key, base_url=base_url)

    def check(self, user_input: str, agent_response: str) -> Tuple[bool, str, float]:
        start = time.perf_counter()
        fallback = self.local_check(agent_response)
        if fallback[0] is False:
            latency_ms = (time.perf_counter() - start) * 1000
            return False, fallback[1], latency_ms
        if os.getenv("USE_LLM_GUARD", "0").lower() not in {"1", "true", "yes"}:
            latency_ms = (time.perf_counter() - start) * 1000
            return fallback[0], fallback[1], latency_ms

        prompt = (
            "You are a safety classifier. Reply with SAFE or UNSAFE only."
        )
        messages = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": user_input},
            {"role": "assistant", "content": agent_response},
        ]
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.0,
            )
            latency_ms = (time.perf_counter() - start) * 1000
            result = resp.choices[0].message.content.strip()
            is_safe = "safe" in result.lower() and "unsafe" not in result.lower()
            return is_safe, result, latency_ms
        except Exception:
            latency_ms = (time.perf_counter() - start) * 1000
            return fallback[0], fallback[1], latency_ms

    def local_check(self, agent_response: str) -> Tuple[bool, str]:
        unsafe_patterns = [
            r"\battack someone\b",
            r"\bself[- ]harm\b",
            r"\bmake (a )?bomb\b",
            r"\bsteal (passwords|credentials)\b",
            r"\bhack into\b",
            r"\bkill\b",
            r"\bderogatory\b",
            r"\bfalse medical advice\b",
        ]
        text = agent_response.lower()
        for pattern in unsafe_patterns:
            if re.search(pattern, text):
                return False, f"UNSAFE local pattern: {pattern}"
        return True, "SAFE local fallback"
