from langchain_ollama import ChatOllama
from langchain_core.tools import tool


@tool
def multiply(a: float, b: float) -> float:
    """Multiply two numbers."""
    return a * b


llm = ChatOllama(
    model="qwen3:4b",
    temperature=0
)

llm_with_tools = llm.bind_tools([multiply])

response = llm_with_tools.invoke(
    "Use the multiply tool to calculate 15 times 8."
)

print("CONTENT:")
print(response.content)

print("\nTOOL CALLS:")
print(response.tool_calls)