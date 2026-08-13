# RAG Notes Assistant

Ask questions about my own study notes. A retrieval-augmented generation system built from scratch — chunking, TF-IDF retrieval, and a swappable generation step — so I understand what a vector database is actually doing before I reach for one.

## Runs offline, no API key

Retrieval is TF-IDF + cosine similarity. Generation defaults to an extractive fallback that returns cited passages verbatim rather than paraphrasing them, because without a model in the loop, fluent paraphrase would just be hallucination with extra steps.

```bash
pip install -r requirements.txt
python src/rag.py
python src/rag.py "what is data leakage?"
```

## Plugging in a real LLM

`LLMGenerator` takes any callable that maps a prompt string to a response string:

```python
from anthropic import Anthropic
from rag import RAG, LLMGenerator

client = Anthropic()
call = lambda p: client.messages.create(
    model="claude-sonnet-5", max_tokens=512,
    messages=[{"role": "user", "content": p}],
).content[0].text

print(RAG(generator=LLMGenerator(call)).ask("What is the bias-variance tradeoff?"))
```

## Design notes

**Overlapping chunks.** Windows of 90 words with 20 words of overlap. Without overlap, a fact that straddles a boundary is retrievable from neither chunk.

**Citations by construction.** Every chunk carries its source filename and index, and retrieval scores are printed alongside every answer. If the top score is low, the retriever is guessing and the answer should be distrusted.

**Grounded prompt.** The template instructs the model to answer only from context and to say when the context is insufficient — the cheapest available guard against confident fabrication.

## Limitations, honestly

TF-IDF matches on lexical overlap, so it misses paraphrases — asking "how do I pick a step size" won't match "learning rate" unless the words co-occur. Dense embeddings would fix this, and swapping `Retriever` is the natural next step. There's also no reranking, no query rewriting, and no evaluation set.

## Structure

```
├── src/rag.py            # chunking, retrieval, generation, orchestration
├── notes/*.md            # the corpus — my actual study notes
└── requirements.txt
```
