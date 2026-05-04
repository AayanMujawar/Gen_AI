"""
E05: Tool-Using Intelligent Agent
===================================
Defines tools that the AI agent can use:
- DuckDuckGo Web Search (find related papers/concepts)
- Wikipedia Lookup (research concepts)
- Calculator (mathematical computations)
"""

from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_community.tools import WikipediaQueryRun


def get_search_tool():
    """Web search tool using DuckDuckGo."""
    search = DuckDuckGoSearchRun()
    search.name = "web_search"
    search.description = (
        "Search the web for information about research topics, papers, "
        "concepts, or any current information. Use this when you need "
        "to find related papers, latest research, or explanations of concepts."
    )
    return search


def get_wiki_tool():
    """Wikipedia lookup tool."""
    api_wrapper = WikipediaAPIWrapper(top_k_results=2, doc_content_chars_max=2000)
    wiki = WikipediaQueryRun(api_wrapper=api_wrapper)
    wiki.name = "wikipedia"
    wiki.description = (
        "Search Wikipedia for detailed explanations of scientific concepts, "
        "algorithms, theories, or historical context. Use this when you need "
        "in-depth background knowledge about a topic."
    )
    return wiki


@tool
def calculator(expression: str) -> str:
    """
    Evaluate a mathematical expression. Useful for computing statistics, 
    percentages, unit conversions, or any numerical calculations related 
    to research data. Input should be a valid Python math expression.
    Example: '(45 * 100) / 200' or '2**10' or 'round(3.14159, 2)'
    """
    try:
        # Only allow safe math operations
        allowed_names = {
            "abs": abs, "round": round, "min": min, "max": max,
            "sum": sum, "pow": pow, "len": len,
        }
        import math
        allowed_names.update({
            k: v for k, v in math.__dict__.items() 
            if not k.startswith("_")
        })
        result = eval(expression, {"__builtins__": {}}, allowed_names)
        return f"Result: {result}"
    except Exception as e:
        return f"Error computing '{expression}': {str(e)}"


def get_all_tools():
    """Get all available tools for the agent."""
    return [
        get_search_tool(),
        get_wiki_tool(),
        calculator,
    ]


def get_tool_descriptions():
    """Get formatted descriptions of all tools."""
    tools = get_all_tools()
    descriptions = []
    for t in tools:
        descriptions.append({
            "name": t.name,
            "description": t.description
        })
    return descriptions
