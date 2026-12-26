# langchain-agent1

Practice project for building LLM apps with LangChain, using local models through [Ollama](https://ollama.com).

## What's here

| File | What it does |
| --- | --- |
| `main-ollama.py` | Hello-world: calls a local Ollama model through `ChatOllama`. |
| `main-crowllm.py` | Hello-world: calls an OpenAI-compatible endpoint (crow-llm) through `ChatOpenAI`. |
| `react-agent.py` | ReAct agent on Ollama with a `get_product_price` tool and tool-call audit logging. |
| `rag.py` | RAG prototype in one script: document ingestion, matching and answering with ChromaDB. |
| `stock_mcp_server.py` | MCP server with a `get_stock_price` tool that checks a symbol against NASDAQ, NYSE, NSE and BSE. |
| `stock_mcp_client.py` | MCP client that starts the stock server and prints a price table for the stocks you name with `--stock-name`. |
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

### Stock price MCP server and client (`stock_mcp_server.py`, `stock_mcp_client.py`)

**Server.** Tool `get_stock_price(symbol, exchange=None)` checks the symbol on NASDAQ, NYSE, NSE and BSE (or only the `exchange` you pass) and returns every listing found with price, currency, change vs previous close and timestamp, plus the exchanges where it is not listed.

- A listing only counts if the data provider reports that exact exchange, so `IBM` is reported as NYSE, not NASDAQ, and `RELIANCE` comes back for both NSE and BSE.
- Accepts `AAPL`, `TCS`, `TCS.NS`, `TCS.BO`, `NSE:TCS` and `NYSE:CHGG`. A suffix or prefix pins the exchange.
- Not supported: BSE numeric scrip codes (for example `500325`) and other US venues such as NYSE American.
- A US ticker is requested once per US exchange, so a query for all exchanges makes 4 requests where 3 would do.
- Data comes from Yahoo Finance's unofficial public endpoint (no API key); it can be delayed or rate limited. Not for trading decisions.
- Written for the `mcp` 2.x SDK (`MCPServer`, which replaced `FastMCP`).

**Client.** Starts the server as a stdio subprocess, sends all queries in one session and prints a table. The server takes tickers, so the client maps a few company names to tickers: `hdfc` → `HDFCBANK` (HDFC Ltd merged into HDFC Bank in 2023), `idfcfirst` → `IDFCFIRSTB`, `apple` → `AAPL`, `microsoft` → `MSFT`, `chegg` → `CHGG`. Any other value is sent as a ticker.

```bash
python stock_mcp_client.py                                  # hdfc, idfcfirst, apple, microsoft
python stock_mcp_client.py --stock-name chegg               # one stock
python stock_mcp_client.py --stock-name tesla infosys TCS   # several; the flag can be repeated, -s is short

python stock_mcp_server.py                                  # run the server alone (stdio)
claude mcp add stock-prices -- uv run --directory "$PWD" python stock_mcp_server.py   # register with Claude Code
```

The stock server and client do not need Ollama or a `.env` file, only internet access.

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
- There are no automated tests yet. The stock server and client were checked by hand against live data.
- This is practice code, not production code.
