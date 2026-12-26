"""MCP client for stock_mcp_server.py: queries stock prices and prints a table.

    python stock_mcp_client.py                                  # hdfc, idfcfirst, apple, microsoft
    python stock_mcp_client.py --stock-name apple               # one stock
    python stock_mcp_client.py --stock-name tesla infosys TCS   # several; the flag may also be repeated

The client starts the server as a stdio subprocess, so nothing needs to be running beforehand.
"""

import argparse
import asyncio
import sys
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER = Path(__file__).parent / "stock_mcp_server.py"

# Company name -> trading symbol. The server takes tickers, not names, so names are resolved here.
# HDFC Ltd merged into HDFC Bank in 2023, so "hdfc" maps to HDFCBANK.
NAME_TO_TICKER = {
    "hdfc": "HDFCBANK",
    "idfcfirst": "IDFCFIRSTB",
    "apple": "AAPL",
    "microsoft": "MSFT",
    "chegg": "CHGG",  # NYSE-listed
}
DEFAULT_QUERIES = ["hdfc", "idfcfirst", "apple", "microsoft"]


async def fetch(session: ClientSession, query: str) -> dict[str, Any]:
    ticker = NAME_TO_TICKER.get(query.lower(), query.upper())
    result = await session.call_tool("get_stock_price", {"symbol": ticker})
    if result.is_error:
        text = " ".join(getattr(c, "text", "") for c in result.content)
        return {
            "query": query, "ticker": ticker, "found": [], "notListedOn": [],
            "errors": [{"exchange": "-", "detail": text}],
        }
    # Put the server's fields first so our own query/ticker (what the user typed) win.
    return {**result.structured_content, "query": query, "ticker": ticker}


def print_table(results: list[dict[str, Any]]) -> None:
    print(f"{'QUERY':<12} {'TICKER':<11} {'EXCHANGE':<8} {'NAME':<28} {'PRICE':>10} {'CHG %':>7}  AS OF (UTC)")
    print("-" * 100)
    for r in results:
        for f in r["found"]:
            pct = f"{f['changePercent']:+.2f}" if f["changePercent"] is not None else "-"
            as_of = (f["asOf"] or "-")[:16].replace("T", " ")
            print(
                f"{r['query']:<12} {r['ticker']:<11} {f['exchange']:<8} {(f['name'] or '-')[:28]:<28} "
                f"{f['price']:>7.2f} {f['currency']:<3} {pct:>7}  {as_of}"
            )
        if not r["found"] and r["notListedOn"]:
            print(f"{r['query']:<12} {r['ticker']:<11} not found on {', '.join(r['notListedOn'])}")
        for e in r["errors"]:
            print(f"{'':<12} {'':<11} ERROR {e['exchange']}: {e['detail']}")
    print("\nUnofficial, possibly delayed data. Not for trading decisions.")


async def main(queries: list[str]) -> None:
    params = StdioServerParameters(command=sys.executable, args=[str(SERVER)])
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = [t.name for t in (await session.list_tools()).tools]
            if "get_stock_price" not in tools:
                sys.exit(f"Server does not offer get_stock_price (tools: {tools})")
            results = await asyncio.gather(*(fetch(session, q) for q in queries))
    print_table(list(results))


def parse_args(argv: list[str] | None = None) -> list[str]:
    parser = argparse.ArgumentParser(description="Query stock prices through the stock MCP server.")
    parser.add_argument(
        "--stock-name", "-s", nargs="+", action="extend", metavar="NAME",
        help=f"company name or ticker, e.g. apple, hdfc, TCS (default: {', '.join(DEFAULT_QUERIES)})",
    )
    return parser.parse_args(argv).stock_name or DEFAULT_QUERIES


if __name__ == "__main__":
    asyncio.run(main(parse_args()))
