"""
A dependency-light RAG system over local study notes.

Retrieval uses TF-IDF + cosine similarity, so the whole thing runs offline with
no API key. The generation step is behind an interface — plug in an LLM by
implementing `Generator.generate`, or use the built-in extractive fallback.

Run:  python src/rag.py                    # demo questions
      python src/rag.py "your question"    # ask your own
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[1]
NOTES_DIR = ROOT / "notes"


# --------------------------------------------------------------------------- #
# Chunking
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Chunk:
    text: str
    source: str
    index: int


def chunk_text(text: str, source: str, max_words: int = 90, overlap: int = 20) -> list[Chunk]:
    """Split on paragraphs, then pack into overlapping word windows.

    Overlap matters: a fact that straddles a chunk boundary is otherwise
    retrievable from neither chunk.
    """
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    words: list[str] = []
    for para in paragraphs:
        words.extend(para.split())

    chunks: list[Chunk] = []
    step = max(1, max_words - overlap)
    for i, start in enumerate(range(0, max(1, len(words)), step)):
        window = words[start : start + max_words]
        if not window:
            break
        chunks.append(Chunk(text=" ".join(window), source=source, index=i))
        if start + max_words >= len(words):
            break
    return chunks


def load_chunks(notes_dir: Path = NOTES_DIR) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(notes_dir.glob("*.md")):
        chunks.extend(chunk_text(path.read_text(encoding="utf-8"), source=path.name))
    if not chunks:
        raise FileNotFoundError(f"No .md files found in {notes_dir}")
    return chunks


# --------------------------------------------------------------------------- #
# Retrieval
# --------------------------------------------------------------------------- #

class Retriever:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(
            stop_words="english", ngram_range=(1, 2), sublinear_tf=True, min_df=1
        )
        self.matrix = self.vectorizer.fit_transform([c.text for c in chunks])

    def search(self, query: str, k: int = 3) -> list[tuple[Chunk, float]]:
        q = self.vectorizer.transform([query])
        sims = cosine_similarity(q, self.matrix).ravel()
        top = sims.argsort()[::-1][:k]
        return [(self.chunks[i], float(sims[i])) for i in top if sims[i] > 0.0]


# --------------------------------------------------------------------------- #
# Generation
# --------------------------------------------------------------------------- #

class Generator(Protocol):
    def generate(self, question: str, context: list[Chunk]) -> str: ...


class ExtractiveGenerator:
    """No-LLM fallback: returns the retrieved passages verbatim, cited.

    Deliberately does not paraphrase — if there's no model in the loop, inventing
    a fluent answer would just be a hallucination with extra steps.
    """

    def generate(self, question: str, context: list[Chunk]) -> str:
        if not context:
            return "No relevant passage found in the notes."
        parts = [f"[{c.source} #{c.index}] {c.text}" for c in context]
        return "\n\n".join(parts)


PROMPT_TEMPLATE = """Answer the question using only the context below.
If the context does not contain the answer, say so — do not guess.

Context:
{context}

Question: {question}
Answer:"""


class LLMGenerator:
    """Adapter for a real model. Supply any callable that takes a prompt string.

    Example:
        from anthropic import Anthropic
        client = Anthropic()
        call = lambda p: client.messages.create(
            model="claude-sonnet-5", max_tokens=512,
            messages=[{"role": "user", "content": p}],
        ).content[0].text
        gen = LLMGenerator(call)
    """

    def __init__(self, call_model):
        self.call_model = call_model

    def generate(self, question: str, context: list[Chunk]) -> str:
        ctx = "\n\n".join(f"[{c.source} #{c.index}] {c.text}" for c in context)
        return self.call_model(PROMPT_TEMPLATE.format(context=ctx, question=question))


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #

class RAG:
    def __init__(self, generator: Generator | None = None, notes_dir: Path = NOTES_DIR):
        self.retriever = Retriever(load_chunks(notes_dir))
        self.generator = generator or ExtractiveGenerator()

    def ask(self, question: str, k: int = 3) -> str:
        hits = self.retriever.search(question, k=k)
        scores = ", ".join(f"{c.source}#{c.index}={s:.2f}" for c, s in hits) or "none"
        answer = self.generator.generate(question, [c for c, _ in hits])
        return f"Q: {question}\nRetrieved: {scores}\n\n{answer}"


DEMO_QUESTIONS = [
    "What is the bias-variance tradeoff?",
    "Why should I not evaluate on the training set?",
    "How does gradient descent choose a step size?",
]


def main() -> None:
    rag = RAG()
    print(f"Indexed {len(rag.retriever.chunks)} chunks from {NOTES_DIR.name}/\n")

    questions = sys.argv[1:] or DEMO_QUESTIONS
    for q in questions:
        print("=" * 72)
        print(rag.ask(q))
        print()


if __name__ == "__main__":
    main()
