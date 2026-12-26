"""ReAct agent on a local Ollama model with a product-price tool.

The tool queries DummyJSON (https://dummyjson.com), a free open-source
e-commerce API, so no API key is needed. The model must support tool calling
(e.g. qwen2.5:7b, llama3.1).
"""

import logging
import os
import time

import httpx
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

load_dotenv(override=True)  # loads OLLAMA_MODEL / OLLAMA_BASE_URL from .env

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")
log = logging.getLogger("react-agent")

PRODUCTS_API = "https://dummyjson.com/products/search"


@tool
def get_product_price(product_name: str) -> str:
    """Get the price (USD) of a product from the open-source commerce API.

    Args:
        product_name: Short search term, e.g. "macbook pro".
    """
    log.info("get_product_price: GET %s q=%r", PRODUCTS_API, product_name)
    try:
        res = httpx.get(
            PRODUCTS_API,
            params={"q": product_name, "limit": 5, "select": "title,price,discountPercentage,brand,stock"},
            timeout=10,
        )
        res.raise_for_status()
    except httpx.HTTPError as e:
        log.error("get_product_price: API call failed: %s", type(e).__name__)
        return f"Could not reach the product API: {type(e).__name__}"

    products = res.json().get("products", [])
    log.info("get_product_price: HTTP %s, %d product(s) returned", res.status_code, len(products))
    if not products:
        return f"No products found matching '{product_name}'."
    return "\n".join(
        f"{p['title']} ({p.get('brand', 'n/a')}): ${p['price']} "
        f"({p.get('discountPercentage', 0)}% discount, {p.get('stock', '?')} in stock)"
        for p in products
    )


class ToolAudit(BaseCallbackHandler):
    """Logs every tool invocation the agent makes, as proof the tool was really called."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self._started: dict = {}

    def on_tool_start(self, serialized, input_str, *, run_id, **kwargs):
        name = (serialized or {}).get("name") or kwargs.get("name", "?")
        self.calls.append(name)
        self._started[run_id] = time.perf_counter()
        log.info("TOOL START  %s input=%s", name, input_str)

    def on_tool_end(self, output, *, run_id, **kwargs):
        took = time.perf_counter() - self._started.pop(run_id, time.perf_counter())
        text = getattr(output, "content", output)
        log.info("TOOL END    (%.2fs) output=%s", took, str(text).replace("\n", " | "))

    def on_tool_error(self, error, *, run_id, **kwargs):
        log.error("TOOL ERROR  %s: %s", type(error).__name__, error)


def log_trace(messages) -> None:
    """Replays the conversation: what the model asked for and what each tool returned."""
    for m in messages:
        if isinstance(m, AIMessage) and m.tool_calls:
            for c in m.tool_calls:
                log.info("TRACE model requested tool %s args=%s (id=%s)", c["name"], c["args"], c["id"])
        elif isinstance(m, ToolMessage):
            log.info("TRACE tool %s replied (id=%s, status=%s)", m.name, m.tool_call_id, m.status)
        elif isinstance(m, AIMessage):
            log.info("TRACE model final answer produced")


def build_agent():
    llm = ChatOllama(
        model=os.getenv("OLLAMA_MODEL"),
        base_url=os.getenv("OLLAMA_BASE_URL"),
        temperature=0,
    )
    # create_agent builds a ReAct-style loop: reason -> call tool -> observe -> answer.
    return create_agent(
        llm,
        tools=[get_product_price],
        system_prompt=(
            "You are a shopping assistant. Use get_product_price to look up prices; "
            "never guess a price. Quote the price in USD and name the exact product matched."
        ),
    )


def main() -> None:
    agent = build_agent()
    audit = ToolAudit()
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "What is the price of a MacBook Pro laptop?"}]},
        config={"callbacks": [audit]},
    )
    log_trace(result["messages"])
    if "get_product_price" in audit.calls:
        log.info("PROOF: get_product_price was called %d time(s)", audit.calls.count("get_product_price"))
    else:
        log.warning("PROOF FAILED: the agent answered without calling get_product_price")
    print(result["messages"][-1].content)


if __name__ == "__main__":
    main()
