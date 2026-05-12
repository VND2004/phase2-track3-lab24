import json
import os
import re
from dataclasses import dataclass
from typing import Iterable, List, Tuple

from dotenv import load_dotenv
from langchain_core.embeddings import Embeddings
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI
from sklearn.feature_extraction.text import TfidfVectorizer


load_dotenv()


def _normalize_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_corpus(corpus_path: str) -> List[dict]:
    with open(corpus_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data


def build_chunks(docs: List[dict], chunk_words: int = 400, overlap_words: int = 50) -> List[dict]:
    chunks = []
    for doc in docs:
        words = _normalize_text(doc.get("content", "")).split(" ")
        if not words:
            continue
        start = 0
        while start < len(words):
            end = min(start + chunk_words, len(words))
            chunk_text = " ".join(words[start:end])
            chunks.append({
                "source": doc.get("source"),
                "title": doc.get("title"),
                "url": doc.get("url"),
                "content": chunk_text,
            })
            if end == len(words):
                break
            start = max(0, end - overlap_words)
    return chunks


def chunks_to_documents(chunks: List[dict]) -> List[Document]:
    docs = []
    for c in chunks:
        meta = {"source": c.get("source"), "title": c.get("title"), "url": c.get("url")}
        docs.append(Document(page_content=c.get("content", ""), metadata=meta))
    return docs


@dataclass
class TfidfIndex:
    vectorizer: TfidfVectorizer
    matrix: object
    chunks: List[dict]


class TfidfEmbeddings(Embeddings):
    def __init__(self, vectorizer: TfidfVectorizer):
        self.vectorizer = vectorizer

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        mat = self.vectorizer.transform(texts)
        return mat.toarray().tolist()

    def embed_query(self, text: str) -> List[float]:
        mat = self.vectorizer.transform([text])
        return mat.toarray()[0].tolist()


def build_tfidf_index(chunks: List[dict]) -> TfidfIndex:
    corpus = [c.get("content", "") for c in chunks]
    vectorizer = TfidfVectorizer(max_features=20000, ngram_range=(1, 2))
    matrix = vectorizer.fit_transform(corpus)
    return TfidfIndex(vectorizer=vectorizer, matrix=matrix, chunks=chunks)


def retrieve_top_k(index: TfidfIndex, query: str, top_k: int = 3) -> List[dict]:
    q_vec = index.vectorizer.transform([query])
    scores = (index.matrix @ q_vec.T).toarray().ravel()
    top_idx = scores.argsort()[::-1][:top_k]
    return [index.chunks[i] for i in top_idx]


def format_contexts(chunks: Iterable[dict]) -> List[str]:
    contexts = []
    for c in chunks:
        title = c.get("title") or "Untitled"
        contexts.append(f"{title}: {c.get('content', '')}")
    return contexts


def get_chat_llm(model: str | None = None, temperature: float = 0.2) -> ChatOpenAI:
    api_key = os.getenv("NVIDIA_API_KEY")
    base_url = os.getenv("NVIDIA_BASE_URL")
    model_name = model or os.getenv("AGENT_MODEL", "openai/gpt-oss-20b")
    return ChatOpenAI(
        model=model_name,
        temperature=temperature,
        api_key=api_key,
        base_url=base_url,
        max_retries=2,
    )
