import asyncio
import time

from langchain_ollama import ChatOllama
from langchain.agents import create_agent
from langchain_mcp_adapters.client import MultiServerMCPClient


async def main():

    start = time.perf_counter()

    mcp_client = MultiServerMCPClient(
        {
            "math": {
                "transport": "stdio",
                "command": "python",
                "args": ["mcp_math_server.py"],
            }
        }
    )

    tools = await mcp_client.get_tools()

    print(f"Discovery: {time.perf_counter() - start:.2f}s")

    print("Tools discovered:")
    for tool in tools:
        print("-", tool.name)

    llm = ChatOllama(model="qwen3:4b",temperature=0,reasoning=False)

    agent = create_agent(model=llm, tools=tools)

    print("\nCalling agent...")
    start_agent = time.perf_counter()
    prompt = input('Gib zwei Zahlen zum Multiplizieren ein (z.B. 15 8): ')
    result = await agent.ainvoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "Multiply these two numbers using the multiply tool: " + prompt
                }
            ]
        }
    )

    print(f"\nAgent time: {time.perf_counter() - start_agent:.2f}s")
    print("Answer:", result["messages"][-1].content)


asyncio.run(main())