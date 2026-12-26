"""RAG prototype: ingestion + matching + answering in one script.

    python rag.py ingest docs/ notes.md     # chunk + embed + store (idempotent)
    python rag.py query "What is the refund window?"   # retrieve matches, answer with nemotron-mini
    python rag.py demo                      # ingest ./rag_docs, run sample questions
    python rag.py stats                     # how many chunks are stored

Vector store: ChromaDB (persistent, ./chroma_db).
LLM: nemotron-mini via Ollama (OLLAMA_MODEL is NOT used here; RAG_MODEL defaults to nemotron-mini).
Embeddings: nomic-embed-text through Ollama (`ollama pull nomic-embed-text`). nemotron-mini cannot embed, and
Chroma's built-in default embedder breaks with tokenizers 1.x. Changing EMBED_MODEL needs a fresh ./chroma_db
(vectors from different models are not comparable).
"""

import argparse
import hashlib
import logging
import os
import sys
from pathlib import Path

import chromadb
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
from dotenv import load_dotenv
from langchain_ollama import ChatOllama, OllamaEmbeddings

load_dotenv(override=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")
log = logging.getLogger("rag")
for noisy in ("httpx", "chromadb", "httpcore"):
    logging.getLogger(noisy).setLevel(logging.WARNING)

DB_PATH = os.getenv("CHROMA_PATH", "./chroma_db")
COLLECTION = os.getenv("CHROMA_COLLECTION", "docs")
LLM_MODEL = os.getenv("RAG_MODEL", "nemotron-mini")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
OLLAMA_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# nemotron-mini has a small (4k) context window, so keep chunks and top-k modest.
CHUNK_CHARS = 800
CHUNK_OVERLAP = 100
TOP_K = 3
SUPPORTED = {".txt", ".md"}

DOCS_DIR = Path(__file__).parent / "rag_docs"  # sample documents used by `demo`
SAMPLE_QUESTIONS = [
    "How long do I have to ask for a refund?",
    "How much is express shipping?",
    "Is a cracked screen covered by warranty?",
    "What is the capital of France?",  # not in the docs: the model should say it does not know
]


class OllamaEmbedder(EmbeddingFunction):
    """Chroma embedding function backed by an Ollama embedding model."""

    def __init__(self, model: str) -> None:
        self._emb = OllamaEmbeddings(model=model, base_url=OLLAMA_URL)

    def __call__(self, input: Documents) -> Embeddings:
        return self._emb.embed_documents(list(input))

    @staticmethod
    def name() -> str:
        return "ollama-embedder"


def get_collection() -> chromadb.Collection:
    client = chromadb.PersistentClient(path=DB_PATH)
    # cosine distance: 0 = identical, larger = less similar
    return client.get_or_create_collection(
        COLLECTION, metadata={"hnsw:space": "cosine"}, embedding_function=OllamaEmbedder(EMBED_MODEL)
    )


# ---------- ingestion ----------

def chunk_text(text: str) -> list[str]:
    """Split on paragraphs, packing them into ~CHUNK_CHARS chunks with a small overlap."""
    chunks: list[str] = []
    current = ""
    for para in (p.strip() for p in text.split("\n\n")):
        if not para:
            continue
        while len(para) > CHUNK_CHARS:  # a single huge paragraph: hard split
            if current:
                chunks.append(current)
                current = ""
            chunks.append(para[:CHUNK_CHARS])
            para = para[CHUNK_CHARS - CHUNK_OVERLAP :]
        if current and len(current) + len(para) + 2 > CHUNK_CHARS:
            chunks.append(current)
            current = current[-CHUNK_OVERLAP:] + "\n\n" + para
        else:
            current = f"{current}\n\n{para}" if current else para
    if current:
        chunks.append(current)
    return chunks


def ingest_text(col: chromadb.Collection, source: str, text: str) -> int:
    chunks = chunk_text(text)
    if not chunks:
        return 0
    # Deterministic ids: re-ingesting the same content overwrites, never duplicates.
    ids = [hashlib.sha1(f"{source}:{i}:{c}".encode()).hexdigest()[:20] for i, c in enumerate(chunks)]
    col.upsert(
        ids=ids,
        documents=chunks,
        metadatas=[{"source": source, "chunk": i} for i in range(len(chunks))],
    )
    return len(chunks)


def ingest_paths(col: chromadb.Collection, paths: list[str]) -> None:
    files: list[Path] = []
    for p in map(Path, paths):
        files += sorted(f for f in p.rglob("*") if f.suffix.lower() in SUPPORTED) if p.is_dir() else [p]
    total = 0
    for f in files:
        if f.suffix.lower() not in SUPPORTED:
            log.warning("skipping %s (supported: %s)", f, ", ".join(sorted(SUPPORTED)))
            continue
        n = ingest_text(col, f.name, f.read_text(encoding="utf-8", errors="replace"))
        log.info("ingested %s -> %d chunk(s)", f.name, n)
        total += n
    log.info("ingestion done: %d chunk(s) added/updated, %d stored in total", total, col.count())


# ---------- matching + answering ----------

def retrieve(col: chromadb.Collection, question: str, k: int = TOP_K) -> list[dict]:
    res = col.query(query_texts=[question], n_results=k)
    return [
        {"text": d, "source": m["source"], "chunk": m["chunk"], "distance": dist}
        for d, m, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
    ]


def answer(question: str, matches: list[dict]) -> str:
    context = "\n\n".join(f"[{i}] ({m['source']})\n{m['text']}" for i, m in enumerate(matches, 1))
    prompt = (
        "Answer the question using ONLY the context below. Cite sources like [1]. "
        'If the context does not contain the answer, reply exactly: "I don\'t know based on the documents."\n\n'
        f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    )
    llm = ChatOllama(model=LLM_MODEL, base_url=OLLAMA_URL, temperature=0)
    return llm.invoke(prompt).content.strip()


def ask(col: chromadb.Collection, question: str) -> None:
    if col.count() == 0:
        sys.exit("The store is empty. Run `python rag.py ingest <files>` (or `demo`) first.")
    matches = retrieve(col, question)
    print(f"\nQ: {question}")
    print("Matches:")
    for i, m in enumerate(matches, 1):
        preview = " ".join(m["text"].split())[:90]
        print(f"  [{i}] {m['source']}#{m['chunk']}  distance={m['distance']:.3f}  {preview}...")
    print(f"A ({LLM_MODEL}): {answer(question, matches)}")


def main() -> None:
    ap = argparse.ArgumentParser(description="RAG prototype: ChromaDB + nemotron-mini")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ingest", help="ingest .txt/.md files or folders")
    p.add_argument("paths", nargs="+")
    p = sub.add_parser("query", help="ask a question against the ingested documents")
    p.add_argument("question")
    sub.add_parser("demo", help="ingest the sample docs in ./rag_docs and ask sample questions")
    sub.add_parser("stats", help="show stored chunk count")
    args = ap.parse_args()

    col = get_collection()
    if args.cmd == "ingest":
        ingest_paths(col, args.paths)
    elif args.cmd == "query":
        ask(col, args.question)
    elif args.cmd == "stats":
        print(f"{col.count()} chunk(s) in '{COLLECTION}' at {DB_PATH}")
    else:
        ingest_paths(col, [str(DOCS_DIR)])
        for q in SAMPLE_QUESTIONS:
            ask(col, q)


if __name__ == "__main__":
    main()
