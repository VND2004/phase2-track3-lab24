import os
import re
from typing import List, Tuple

from .rag_utils import (
    build_chunks,
    build_tfidf_index,
    format_contexts,
    get_chat_llm,
    load_corpus,
    retrieve_top_k,
)


class RagPipeline:
    def __init__(self, corpus_path: str, top_k: int = 3):
        docs = load_corpus(corpus_path)
        chunks = build_chunks(docs)
        self.index = build_tfidf_index(chunks)
        self.top_k = top_k
        self.llm = get_chat_llm()

    def retrieve(self, question: str) -> List[str]:
        chunks = retrieve_top_k(self.index, question, top_k=self.top_k)
        return format_contexts(chunks)

    def answer(self, question: str) -> Tuple[str, List[str]]:
        contexts = self.retrieve(question)
        if os.getenv("USE_LLM_RAG", "0").lower() not in {"1", "true", "yes"}:
            return self.local_answer(contexts), contexts

        prompt = (
            "Answer the question using only the provided context. "
            "If the context is insufficient, say you do not know.\n\n"
            f"Question: {question}\n\n"
            f"Context:\n- " + "\n- ".join(contexts)
        )
        try:
            result = self.llm.invoke(prompt)
            return result.content.strip(), contexts
        except Exception:
            joined = " ".join(contexts)
            sentences = re.split(r"(?<=[.!?])\s+", joined)
            answer = next((s.strip() for s in sentences if len(s.split()) >= 8), "")
            if not answer:
                answer = " ".join(joined.split()[:60])
            return answer, contexts

    def local_answer(self, contexts: List[str]) -> str:
        joined = " ".join(contexts)
        sentences = re.split(r"(?<=[.!?])\s+", joined)
        answer = next((s.strip() for s in sentences if len(s.split()) >= 8), "")
        if not answer:
            answer = " ".join(joined.split()[:60])
        return answer
