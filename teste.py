
from langchain_ollama import ChatOllama
from langchain_core.messages import AIMessage
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_tavily import TavilySearch
from langgraph.graph import StateGraph, START, END
import os
import dotenv
import sys
from typing import TypedDict

class State(TypedDict):
    mensages: list[str]
    question: str
    answer: int

dotenv.load_dotenv()

base_url = os.environ["OLLAMA_BASE_URL"]
api_key = os.environ["OLLAMA_API_KEY"]
model = os.environ["OLLAMA_MODEL"]

system_prompt: str = "You are my assistent helper. You can only talk in english, if the question is in other language explain it. Don't use latex or other type of marker as $$, you are in a terminal."

history = [SystemMessage(system_prompt)]

llm = ChatOllama(model=model, base_url=base_url, client_kwargs={"headers": {"Authorization": f"Bearer {api_key}"}}, temperature=2, repeat_penalty=1.5)
#llm = ChatOllama(model=model, base_url=base_url, temperature=0.7)

def get_power_result(base: int, exponent: int) -> int:
    """
    Calculate and get the result from the base power to the exponent.

    Args:
        base: a integer representing the base.
        exponent: a integer representing the exponent.
    """
    print("power teste")
    return base**exponent

def search(topic: str):
    """
    Search information that you don't know.

    Args:
        topic: the theme and concept that you don't know and want to get information.
    """
    search = TavilySearch(max_results=5, search_depth="basic", topic=topic)
    return search

llm = llm.bind_tools([get_power_result, search])

def get_llm_response(prompt: str) -> AIMessage:
    response = llm.invoke(prompt)
    return response


if __name__ == "__main__":
    try: 
        while True:
            prompt: str = input("prompt:")
            history.append(HumanMessage(content=prompt))

            response: AIMessage = get_llm_response(history)
            print(f"response: {response.content}")
            print(f"tools calls: {response.tool_calls}")
            history.append(response)
    except KeyboardInterrupt:
        print("Interrupted")
    except Exception:
        print("Error")

        