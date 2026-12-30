# python -m pip install "langchain>=1.4,<2" "langchain-openai>=1.6.3,<2"
"""نرخ‌ها فرضی‌ان. فرستادن سوال و نتیجه ابزارها به OpenAI هزینه داره."""

from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.errors import GraphRecursionError

amount, currency = 150, "USD"
rates = {"USD": 68500, "EUR": 74200, "GBP": 86800}


@tool
def multiply(a: int, b: int) -> int:
    """دو عدد صحیح رو در هم ضرب می‌کنه."""
    return a * b


@tool
def get_exchange_rate(currency: str) -> int | str:
    """نرخ فرضی یک واحد ارز رو به تومن برمی‌گردونه. ورودی کد ارز، مثل USD."""
    return rates.get(currency.upper(), "ارز پیدا نشد")


def show_result(messages):
    pending, failed = set(), set()
    for msg in messages:
        if msg.type == "ai":
            for call in msg.tool_calls:
                pending.add(call["id"])
                failed.discard(call["name"])
        elif msg.type == "tool":
            pending.discard(msg.tool_call_id)
            print("ابزار:", msg.name, msg.status, msg.text)
            if msg.status != "success":
                failed.add(msg.name)
    if pending or failed:
        print("نتیجه یکی از ابزارها نرسید یا خطا داشت.")
        return
    reply = messages[-1]
    if (
        reply.type != "ai"
        or reply.response_metadata.get("status") != "completed"
        or reply.invalid_tool_calls
        or not reply.text.strip()
        or any(isinstance(b, dict) and b["type"] == "refusal" for b in reply.content)
    ):
        print("جواب متنی کامل نگرفتیم.")
        return
    print("جواب ایجنت:", reply.text)


if __name__ == "__main__":
    llm = ChatOpenAI(model="gpt-6-luna", output_version="responses/v1")
    agent = create_agent(llm, tools=[multiply, get_exchange_rate])
    messages = [("user", f"طبق جدول نمونه، {amount} {currency} چند تومانه؟")]
    try:
        result = agent.invoke({"messages": messages}, config={"recursion_limit": 10})
    except GraphRecursionError:
        print("به سقف قدم‌ها رسیدیم. محاسبه ناتمام موند.")
    else:
        show_result(result["messages"])

    rate = rates.get(currency.upper())
    if rate is not None:
        print("حساب خودمون:", f"{amount * rate:,}", "تومان")
