"""MCP server: stock price lookup across NASDAQ, NYSE, NSE and BSE.

Tool: get_stock_price(symbol, exchange=None)

The symbol is checked against all four exchanges (or just the one requested). A listing only counts
when the data provider reports that exact exchange for the instrument, so a plain "IBM" is reported
as NYSE, not NASDAQ, and "RELIANCE" is reported separately for NSE and BSE.

Data: Yahoo Finance's public chart endpoint (no API key). It is unofficial and can be delayed, rate
limited or change without notice. Do not use these prices for trading decisions.

Run (stdio):  python stock_mcp_server.py
"""

import asyncio
import logging
import re
from datetime import UTC, datetime
from typing import Any, Literal

import httpx
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; stock-mcp-server/0.1)"}
TIMEOUT = 10.0

# httpx logs every request URL at INFO; keep the stdio server quiet.
logging.getLogger("httpx").setLevel(logging.WARNING)

Exchange = Literal["NASDAQ", "NYSE", "NSE", "BSE"]
EXCHANGES: tuple[Exchange, ...] = ("NASDAQ", "NYSE", "NSE", "BSE")

# How each exchange is spelled in a Yahoo ticker, and the exchange codes Yahoo reports for it.
_SUFFIX: dict[Exchange, str] = {"NASDAQ": "", "NYSE": "", "NSE": ".NS", "BSE": ".BO"}
_YAHOO_CODES: dict[Exchange, set[str]] = {
    "NASDAQ": {"NMS", "NGM", "NCM"},  # Global Select, Global Market, Capital Market
    "NYSE": {"NYQ"},
    "NSE": {"NSI"},
    "BSE": {"BSE", "BOM"},
}
_SYMBOL_RE = re.compile(r"^[A-Z0-9&\-]{1,20}$")  # base symbol; no dots, slashes or query characters

mcp = MCPServer(
    "stock-prices",
    instructions=(
        "Look up the latest stock price for a ticker symbol on NASDAQ, NYSE, NSE (India) and BSE (India). "
        "Call get_stock_price with the plain symbol; it reports every exchange where the symbol is listed."
    ),
)


def parse_symbol(raw: str, exchange: Exchange | None) -> tuple[str, list[Exchange]]:
    """Split user input into (base symbol, exchanges to check).

    Accepts "AAPL", "RELIANCE.NS", "TCS.BO" and "NSE:TCS". An explicit suffix or prefix wins over
    the `exchange` argument; a conflict between the two is an error."""
    text = raw.strip().upper()
    forced: Exchange | None = None
    for ex in EXCHANGES:
        if text.startswith(f"{ex}:"):
            forced, text = ex, text[len(ex) + 1 :]
            break
    else:
        for ex, suffix in _SUFFIX.items():
            if suffix and text.endswith(suffix):
                forced, text = ex, text[: -len(suffix)]
                break
    if not _SYMBOL_RE.match(text):
        raise ValueError(
            f"'{raw}' is not a valid symbol. Use letters, digits, '&' or '-' (for example AAPL, TCS, M&M)."
        )
    if forced and exchange and forced != exchange:
        raise ValueError(f"Symbol '{raw}' names {forced} but exchange={exchange} was requested.")
    chosen = forced or exchange
    return text, [chosen] if chosen else list(EXCHANGES)


async def _lookup(client: httpx.AsyncClient, symbol: str, exchange: Exchange) -> dict[str, Any]:
    """Look one symbol up on one exchange. Returns {"status": "found"|"not_listed"|"error", ...}."""
    yahoo_symbol = symbol + _SUFFIX[exchange]
    try:
        res = await client.get(
            CHART_URL.format(symbol=yahoo_symbol), params={"range": "1d", "interval": "1d"}
        )
    except httpx.HTTPError as e:
        return {"exchange": exchange, "status": "error", "detail": f"Request failed: {type(e).__name__}"}
    if res.status_code == 404:
        return {"exchange": exchange, "status": "not_listed"}
    if res.status_code != 200:
        return {"exchange": exchange, "status": "error", "detail": f"Data provider returned HTTP {res.status_code}"}

    try:
        meta = res.json()["chart"]["result"][0]["meta"]
        price = meta["regularMarketPrice"]
    except (KeyError, IndexError, TypeError, ValueError):
        return {"exchange": exchange, "status": "not_listed"}

    # A symbol can resolve on a different exchange than the one asked for (plain "IBM" is NYSE).
    if meta.get("exchangeName") not in _YAHOO_CODES[exchange]:
        return {"exchange": exchange, "status": "not_listed"}

    previous = meta.get("chartPreviousClose")
    change = round(price - previous, 4) if isinstance(previous, (int, float)) else None
    pct = round(change / previous * 100, 2) if change is not None and previous else None
    as_of = meta.get("regularMarketTime")
    return {
        "exchange": exchange,
        "status": "found",
        "symbol": yahoo_symbol,
        "name": meta.get("longName") or meta.get("shortName"),
        "price": price,
        "currency": meta.get("currency"),
        "previousClose": previous,
        "change": change,
        "changePercent": pct,
        "asOf": datetime.fromtimestamp(as_of, UTC).isoformat() if isinstance(as_of, (int, float)) else None,
    }


@mcp.tool()
async def get_stock_price(symbol: str, exchange: Exchange | None = None) -> dict[str, Any]:
    """Get the latest price for a stock symbol, checked against NASDAQ, NYSE, NSE and BSE.

    Args:
        symbol: Ticker symbol, e.g. "AAPL", "RELIANCE", "TCS". Use the trading symbol; BSE numeric scrip
            codes (e.g. 500325) are not supported by the data provider.
            "NSE:TCS" / "TCS.NS" and "BSE:TCS" / "TCS.BO" pin the exchange.
        exchange: Optional. Restrict the check to "NASDAQ", "NYSE", "NSE" or "BSE". Default: check all four.

    Returns the listings found (price, currency, change vs previous close, timestamp) and the
    exchanges where the symbol was not listed. Prices are in each exchange's currency (USD / INR).
    """
    try:
        base, targets = parse_symbol(symbol, exchange)
    except ValueError as e:
        raise ToolError(str(e)) from None  # ToolError text is shown to the caller
    async with httpx.AsyncClient(headers=HEADERS, timeout=TIMEOUT) as client:
        results = await asyncio.gather(*(_lookup(client, base, ex) for ex in targets))

    found = [{k: v for k, v in r.items() if k != "status"} for r in results if r["status"] == "found"]
    return {
        "query": symbol,
        "checked": targets,
        "found": found,
        "notListedOn": [r["exchange"] for r in results if r["status"] == "not_listed"],
        "errors": [{"exchange": r["exchange"], "detail": r["detail"]} for r in results if r["status"] == "error"],
        "disclaimer": "Unofficial, possibly delayed data. Not for trading decisions.",
    }


if __name__ == "__main__":
    mcp.run()  # stdio transport
