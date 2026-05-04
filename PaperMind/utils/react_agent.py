"""
E06: ReAct (Reasoning and Acting) Loop
========================================
Implements the ReAct agent pattern where the LLM explicitly
shows its Thought → Action → Observation reasoning loop.
"""

from langchain.agents import AgentExecutor, create_react_agent
from langchain_core.prompts import PromptTemplate
from utils.agent_tools import get_all_tools


# ReAct prompt template — explicitly shows Thought/Action/Observation loop
REACT_PROMPT_TEMPLATE = """You are PaperMind Research Agent — an AI assistant that helps 
engineering students understand research papers by searching for information, 
looking up concepts, and performing calculations.

Answer the following questions as best you can. You have access to the following tools:

{tools}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Important rules:
- Always start with a Thought
- Be thorough in your research — use multiple tools if needed
- Explain concepts in simple, student-friendly language
- If a tool returns an error, try a different approach

Begin!

Question: {input}
Thought:{agent_scratchpad}"""


def create_react_agent_executor(llm, tools=None):
    """
    Create a ReAct agent with explicit reasoning loop.
    
    Args:
        llm: LangChain LLM instance
        tools: List of tools (uses defaults if None)
    
    Returns:
        AgentExecutor with ReAct agent
    """
    if tools is None:
        tools = get_all_tools()

    prompt = PromptTemplate.from_template(REACT_PROMPT_TEMPLATE)

    agent = create_react_agent(llm, tools, prompt)

    executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        handle_parsing_errors=True,
        max_iterations=6,
        return_intermediate_steps=True,
    )

    return executor


def run_react_agent(executor, query):
    """
    Run the ReAct agent and capture all intermediate steps.
    
    Args:
        executor: AgentExecutor instance
        query: User's question
    
    Returns:
        Dictionary with 'output' (final answer) and 'steps' (reasoning trace)
    """
    try:
        result = executor.invoke({"input": query})

        # Parse intermediate steps into readable format
        steps = []
        for i, (action, observation) in enumerate(result.get("intermediate_steps", [])):
            steps.append({
                "step": i + 1,
                "thought": getattr(action, "log", "").split("Action:")[0].replace("Thought:", "").strip() if hasattr(action, "log") else "",
                "action": action.tool,
                "action_input": action.tool_input,
                "observation": str(observation)[:500]  # Truncate long observations
            })

        return {
            "output": result["output"],
            "steps": steps,
            "success": True
        }
    except Exception as e:
        return {
            "output": f"Agent encountered an error: {str(e)}",
            "steps": [],
            "success": False
        }
