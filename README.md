# langchain-agent1

Practice project for building LLM apps with LangChain, using local models through [Ollama](https://ollama.com).

## What's here

| File | What it does |
| --- | --- |
| `main-ollama.py` | Hello-world: calls a local Ollama model through `ChatOllama`. |
| `main-crowllm.py` | Hello-world: calls an OpenAI-compatible endpoint (crow-llm) through `ChatOpenAI`. |
| `react-agent.py` | ReAct agent on Ollama with a `get_product_price` tool and tool-call audit logging. |
| `rag.py` | RAG prototype in one script: document ingestion, matching and answering with ChromaDB. |
| `rag_docs/` | Sample documents (refund policy, shipping, warranty) used by the RAG demo. |

### ReAct agent (`react-agent.py`)

- Built with `langchain.agents.create_agent`: the model reasons, calls a tool, reads the result, then answers.
- The `get_product_price` tool queries [DummyJSON](https://dummyjson.com), a free open-source commerce API that needs no key. The data is mock catalogue data, not live market prices.
- A `ToolAudit` callback handler logs every tool start, end and error, and the script replays the message trace afterwards. The run ends with a `PROOF` line stating how many times the tool was called, or a warning if the agent answered without calling it.
- The model must support tool calling (for example `qwen2.5:7b`).

```bash
python react-agent.py   # asks: "What is the price of a MacBook Pro laptop?"
```

### RAG prototype (`rag.py`)

- **Ingest:** splits `.txt` and `.md` files into chunks of about 800 characters with a small overlap, embeds them and stores them in a persistent ChromaDB collection in `./chroma_db`. Chunk IDs are hashes, so re-ingesting the same content does not create duplicates.
- **Match:** returns the top 3 chunks by cosine distance, with source file and distance.
- **Answer:** `nemotron-mini` answers from those chunks only and cites them. Chunks and top-k are kept small because its context window is about 4k tokens.
- **Embeddings:** `nomic-embed-text` through Ollama. `nemotron-mini` cannot produce embeddings, and Chroma's built-in embedder breaks with `tokenizers` 1.x. Changing the embedding model needs a fresh `./chroma_db`.

```bash
python rag.py demo                      # ingest ./rag_docs and ask sample questions
python rag.py ingest rag_docs/ notes.md # ingest files or folders (.txt, .md)
python rag.py query "How much is express shipping?"
python rag.py stats                     # show stored chunk count
```

## Setup

Requires Python 3.12+, [uv](https://docs.astral.sh/uv/) and a running Ollama server.

```bash
uv sync
ollama pull nemotron-mini
ollama pull nomic-embed-text
ollama pull qwen2.5:7b        # tool-calling model for the ReAct agent
```

Create a `.env` file (it is git-ignored):

```
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen2.5:7b       # used by main-ollama.py and react-agent.py

# only for main-crowllm.py
CROWLLM_API_KEY=...
CROWLLM_BASE_URL=...
CROWLLM_MODEL=...
```

Optional settings for `rag.py`: `RAG_MODEL` (default `nemotron-mini`), `EMBED_MODEL` (default `nomic-embed-text`), `CHROMA_PATH` (default `./chroma_db`) and `CHROMA_COLLECTION` (default `docs`).

## Notes

- `langchain-gemini` is listed in `pyproject.toml` but not used by any script. The official LangChain package for Gemini is `langchain-google-genai`; consider replacing it.
- This is practice code, not production code.
