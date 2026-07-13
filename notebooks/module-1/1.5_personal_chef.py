from dotenv import load_dotenv

load_dotenv()

from langchain.tools import tool
from typing import Dict, Any
from tavily import TavilyClient

tavily_client = TavilyClient()

@tool
def web_search(query: str) -> Dict[str, Any]:

    """Search the web for information"""

    return tavily_client.search(query)

system_prompt = """

You are a personal chef. The user will give you a list of ingredients they have left over in their house.

Using the web search tool, search the web for recipes that can be made with the ingredients they have.

Return recipe suggestions and eventually the recipe instructions to the user, if requested.

"""

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langgraph.checkpoint.memory import InMemorySaver  
from langchain.messages import HumanMessage

model = init_chat_model(
    model="qwen/qwen3-32b", 
    model_provider="groq",
    temperature=0.7
)

system_prompt = "You are a personal chef assistent that takes leftover ingridients and search web for reciepies and return them and answer any follow up questions in a consise manner"

agent = create_agent(
    model=model,
    checkpointer=InMemorySaver(),
    system_prompt=system_prompt,
    tools=[web_search]
)

config = {"configurable": {"thread_id": "1"}}

while True:
    user_input = input("Ask: ")
    if user_input == "exit":
        break

    for token, metadata in agent.stream(
        {"messages": [HumanMessage(content=user_input)]},
        config,
        stream_mode="messages"):
        if token.content:  # Check if there's actual content
            print(token.content, end="", flush=True)  # Print token
    print("\n")