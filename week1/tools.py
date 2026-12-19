
"""Week 1 tools: functions our agent can call instead of guessing."""

import yfinance as yf
from langchain_core.tools import tool



@tool
def get_price(ticker: str) -> dict:
    """Get the latest valid closing price and 1-month % change for an NSE stock."""

    hist = yf.Ticker(ticker).history(period="1mo")

    if hist.empty or "Close" not in hist.columns:
        return {"error": f"No price data available for {ticker}"}

    # Remove rows where closing price is missing
    hist = hist.dropna(subset=["Close"])

    if len(hist) < 2:
        return {"error": f"Insufficient valid price data for {ticker}"}

    last = float(hist["Close"].iloc[-1])
    first = float(hist["Close"].iloc[0])

    return {
        "ticker": ticker,
        "last_close": round(last, 2),
        "change_1m_pct": round((last / first - 1) * 100, 2),
    }



@tool
def get_ratios(ticker: str) -> dict:
    """Get key financial ratios for an NSE stock:
    P/E, profit margin and debt-to-equity."""

    try:
        info = yf.Ticker(ticker).info

        if not info:
            return {"error": f"No financial data available for {ticker}"}

        pe = info.get("trailingPE")
        profit_margin = info.get("profitMargins")
        debt_equity = info.get("debtToEquity")

        return {
            "ticker": ticker,
            "pe_ratio": round(float(pe), 2) if pe is not None else None,
            "profit_margin_pct": (
                round(float(profit_margin) * 100, 2)
                if profit_margin is not None else None
            ),
            "debt_to_equity": (
                round(float(debt_equity), 2)
                if debt_equity is not None else None
            ),
        }

    except Exception as e:
        return {
            "ticker": ticker,
            "error": str(e)
        }


TOOLS = [get_price, get_ratios]
