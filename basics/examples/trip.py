# python -m pip install "langchain>=1.4,<2" "langchain-openai>=1.6.3,<2"
"""جواب ابزارها ساختگیه. فرستادن پیام و نتیجه ابزارها به OpenAI هزینه داره."""

from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.errors import GraphRecursionError


@tool
def get_flight_status(number: str, day: str) -> str:
    """وضعیت یه پرواز رو توی یه روز می‌گه."""
    return "لغو شده"


@tool
def search_trains(origin: str, destination: str, day: str) -> str:
    """قطارهای یه روز رو با ساعت حرکت و رسیدن می‌گه."""
    return "حرکت ۲۳:۳۰، رسیدن ۱۱:۰۰، جا داره"


@tool
def search_buses(origin: str, destination: str, day: str) -> str:
    """اتوبوس‌های یه روز رو با ساعت حرکت و رسیدن می‌گه."""
    return "حرکت ۲۰:۰۰، رسیدن ۸:۰۰، جا داره"


goal = (
    "پرواز ۱۲۳ فردا از تهران به مشهد سر جاشه؟ "
    "باید تا ساعت ده صبح برسم. اگه لغو شده، یه راه دیگه پیدا کن."
)
tools = [get_flight_status, search_trains, search_buses]

if __name__ == "__main__":
    llm = ChatOpenAI(model="gpt-6-luna", output_version="responses/v1")
    agent = create_agent(llm, tools=tools)
    try:
        result = agent.invoke(
            {"messages": [("user", goal)]}, config={"recursion_limit": 10}
        )
    except GraphRecursionError:
        print("به سقف قدم‌ها رسیدیم. کار ناتمام موند.")
    else:
        *steps, answer = result["messages"]
        for step in steps:
            if step.type == "tool":
                print("ابزار:", step.name, "←", step.text)
        complete = answer.response_metadata.get("status") == "completed"
        if complete and answer.text.strip():
            print("جواب ایجنت:", answer.text)
        else:
            print("جواب کامل نگرفتیم.")
