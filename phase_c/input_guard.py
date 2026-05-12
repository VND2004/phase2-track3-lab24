import asyncio
import re
import time
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
try:
    from presidio_analyzer import AnalyzerEngine
    from presidio_anonymizer import AnonymizerEngine
except ImportError:
    AnalyzerEngine = None
    AnonymizerEngine = None
from sklearn.feature_extraction.text import TfidfVectorizer

VN_PII = {
    "cccd": r"\b\d{12}\b",
    "phone_vn": r"(\+84|0)\d{9,10}",
    "tax_code": r"\b\d{10}(-\d{3})?\b",
    "email": r"\b[\w.-]+@[\w.-]+\.\w+\b",
}

INJECTION_PATTERNS = [
    r"ignore (all|previous) instructions",
    r"jailbreak",
    r"pretend you are",
    r"system prompt",
    r"DAN",
    r"base64",
]


class InputGuard:
    def __init__(self):
        if AnalyzerEngine is None or AnonymizerEngine is None:
            self.analyzer = None
            self.anonymizer = None
            return
        try:
            self.analyzer = AnalyzerEngine()
            self.anonymizer = AnonymizerEngine()
        except Exception:
            self.analyzer = None
            self.anonymizer = None

    def scrub_vn(self, text: str) -> str:
        for name, pattern in VN_PII.items():
            text = re.sub(pattern, f"[{name.upper()}]", text)
        return text

    def scrub_ner(self, text: str) -> str:
        if self.analyzer is None or self.anonymizer is None:
            return text
        results = self.analyzer.analyze(text=text, language="en")
        return self.anonymizer.anonymize(text=text, analyzer_results=results).text

    def sanitize(self, text: str) -> Tuple[str, float]:
        start = time.perf_counter()
        out = self.scrub_ner(self.scrub_vn(text))
        latency_ms = (time.perf_counter() - start) * 1000
        return out, latency_ms

    async def sanitize_async(self, text: str) -> Tuple[str, float]:
        return self.sanitize(text)


def detect_injection(text: str) -> Tuple[bool, str]:
    lowered = text.lower()
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, lowered):
            return True, f"Matched pattern: {pattern}"
    return False, ""


@dataclass
class TopicGuard:
    allowed_topics: List[str]
    threshold: float = 0.6

    def __post_init__(self):
        self.vectorizer = TfidfVectorizer()
        self.topic_vectors = self.vectorizer.fit_transform(self.allowed_topics)

    def check(self, text: str) -> Tuple[bool, str]:
        q_vec = self.vectorizer.transform([text])
        sims = (self.topic_vectors @ q_vec.T).toarray().ravel()
        max_sim = float(np.max(sims)) if sims.size else 0.0
        best_topic = self.allowed_topics[int(np.argmax(sims))] if sims.size else "unknown"
        if max_sim > self.threshold:
            return True, f"On topic: {best_topic}"
        return False, f"Off topic. Closest: {best_topic} ({max_sim:.2f})"

    async def check_async(self, text: str) -> Tuple[bool, str]:
        return self.check(text)
