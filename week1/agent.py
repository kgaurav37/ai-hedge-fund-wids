
"""Week 1: A tiny finance agent using tools and structured output."""

import os
import sys
import re
import json

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

sys.path.append(os.path.dirname(__file__))
from tools import TOOLS

load_dotenv()


# -------------------- LLM SETUP --------------------

def get_llm():
    provider = os.getenv("LLM_PROVIDER", "groq").lower()

    if provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(
            model=os.getenv("OLLAMA_MODEL", "llama3.1"),
            temperature=0
        )

    from langchain_groq import ChatGroq
    return ChatGroq(
        model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
        temperature=0
    )


# -------------------- OUTPUT FORMAT --------------------

class Verdict(BaseModel):
    """The agent's final structured answer."""

    verdict: str = Field(
        description="Short answer to the question"
    )

    numbers_used: dict[str, object] = Field(
        default_factory=dict,
        description="Exact financial numbers used. Must be a dictionary."
    )

    reasoning: str = Field(
        description="Explanation based on the retrieved financial data"
    )


# -------------------- COMPANY DATABASE --------------------

COMPANY_TICKERS = {
    "tcs": "TCS.NS",
    "tata consultancy services": "TCS.NS",
    "infosys": "INFY.NS",
    "reliance": "RELIANCE.NS",
    "reliance industries": "RELIANCE.NS",
    "wipro": "WIPRO.NS",
    "hcl technologies": "HCLTECH.NS",
    "hcl tech": "HCLTECH.NS",
    "icici bank": "ICICIBANK.NS",
    "hdfc bank": "HDFCBANK.NS",
    "state bank of india": "SBIN.NS",
    "sbi": "SBIN.NS",
    "itc": "ITC.NS",
    "bharti airtel": "BHARTIARTL.NS",
}


# -------------------- AGENT --------------------

def run(question: str) -> Verdict:

    llm = get_llm()

    # Step 1: Identify companies in the question
    question_lower = question.lower()

    companies = {}

    for name, ticker in COMPANY_TICKERS.items():
        pattern = r"\b" + re.escape(name) + r"\b"

        if re.search(pattern, question_lower):
            companies[ticker] = name

    if not companies:
        return Verdict(
            verdict="No supported company identified",
            numbers_used={},
            reasoning="Please mention a company supported by the company database."
        )

    print("\nIdentified companies:", list(companies.values()))

    # Step 2: Get available tools
    tool_map = {tool.name: tool for tool in TOOLS}

    results = {}

    # Step 3: Fetch financial ratios for every company
    for ticker in companies:

        print(f"\nFetching financial ratios for {ticker}...")

        try:
            result = tool_map["get_ratios"].invoke(
                {"ticker": ticker}
            )
            results[ticker] = result

            print("  Result:", result)

        except Exception as e:
            results[ticker] = {"error": str(e)}
            print("  Error:", e)

    # Step 4: Fetch prices only if the question requires them
    price_keywords = [
        "price", "stock performance", "stock return",
        "monthly return", "1-month", "share price"
    ]

    if any(word in question_lower for word in price_keywords):

        for ticker in companies:

            print(f"\nFetching price for {ticker}...")

            try:
                result = tool_map["get_price"].invoke(
                    {"ticker": ticker}
                )
                results[ticker]["price_data"] = result

            except Exception as e:
                results[ticker]["price_error"] = str(e)

    # Step 5: Prepare numbers for the final answer
    numbers_used = {}

    for ticker, data in results.items():

        if isinstance(data, dict) and "error" not in data:

            for key, value in data.items():

                if key != "ticker" and value is not None:
                    numbers_used[f"{ticker}_{key}"] = value

    # Step 6: Generate structured final verdict
    final_messages = [
        SystemMessage(
            "You are a careful equity research analyst covering Indian stocks. "
            "Analyse the supplied financial data. "
            "Use only the retrieved numbers. "
            "Never invent or assume missing values. "
            "If data is insufficient, clearly say so. "
            "Return valid JSON matching the Verdict schema. "
            "numbers_used must always be a JSON object, never a list. "
            "If no valid numbers are available, use {}."
        ),

        HumanMessage(
            f"Question: {question}\n\n"
            f"Retrieved financial data:\n"
            f"{json.dumps(results, indent=2, default=str)}\n\n"
            f"Numbers available:\n"
            f"{json.dumps(numbers_used, indent=2, default=str)}\n\n"
            "Compare the companies where appropriate and provide "
            "a structured verdict."
        )
    ]

    answer = llm.with_structured_output(
        Verdict,
        method="json_mode"
    ).invoke(final_messages)

    return answer


# -------------------- MAIN --------------------

if __name__ == "__main__":

    q = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "Is TCS more profitable than Infosys right now?"
    )

    print(f"\nQ: {q}")

    answer = run(q)

    print("\nFINAL ANSWER:")
    print(answer.model_dump_json(indent=2))
