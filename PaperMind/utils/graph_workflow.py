"""
E07 + E08: LangChain Framework & LangGraph Structured Workflow
================================================================
E07 — Uses LangChain LCEL (LangChain Expression Language) throughout
E08 — Implements a StateGraph with conditional routing for paper analysis
"""

from typing import TypedDict, List, Annotated
from langgraph.graph import StateGraph, END, START
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


class PaperAnalysisState(TypedDict):
    """State definition for the paper analysis workflow."""
    query: str
    paper_text: str
    query_type: str
    retrieved_context: str
    analysis: str
    quality_score: int
    final_output: str
    steps_log: List[str]


def create_paper_workflow(llm, retriever=None):
    """
    Create a LangGraph StateGraph for intelligent paper analysis.
    
    Workflow:
    START → classify_query → retrieve_context → generate_analysis → quality_check
                                                                        ↓
                                                              [PASS] → END
                                                              [FAIL] → regenerate → END
    
    Args:
        llm: LangChain LLM instance
        retriever: Vector store retriever (optional)
    
    Returns:
        Compiled LangGraph workflow
    """

    # ---- Node Functions ----

    def classify_query(state: PaperAnalysisState) -> dict:
        """Classify the user's query type for appropriate routing."""
        prompt = ChatPromptTemplate.from_template(
            """Classify this query about a research paper into exactly one category:
- "summary" — asking for paper summary or overview
- "prerequisites" — asking about required prior knowledge
- "jargon" — asking about technical terms or definitions
- "methodology" — asking about methods, algorithms, or approach
- "results" — asking about findings, results, or conclusions
- "general" — any other question

Query: {query}

Respond with ONLY the category name (one word, lowercase):"""
        )
        chain = prompt | llm | StrOutputParser()
        result = chain.invoke({"query": state["query"]}).strip().lower().strip('"')

        valid_types = ["summary", "prerequisites", "jargon", "methodology", "results", "general"]
        query_type = result if result in valid_types else "general"

        return {
            "query_type": query_type,
            "steps_log": state.get("steps_log", []) + [
                f"📋 **Step 1 — Query Classification**: Identified as `{query_type}`"
            ]
        }

    def retrieve_context(state: PaperAnalysisState) -> dict:
        """Retrieve relevant context from vector store or use paper text."""
        context = ""

        if retriever:
            try:
                docs = retriever.invoke(state["query"])
                context = "\n\n".join([doc.page_content for doc in docs])
            except Exception:
                context = state.get("paper_text", "")[:3000]
        else:
            context = state.get("paper_text", "")[:3000]

        return {
            "retrieved_context": context,
            "steps_log": state.get("steps_log", []) + [
                f"🔍 **Step 2 — Context Retrieval**: Retrieved {len(context)} characters of relevant content"
            ]
        }

    def generate_analysis(state: PaperAnalysisState) -> dict:
        """Generate analysis based on query type and context."""
        prompts = {
            "summary": """Based on the research paper context below, provide a structured summary:

Context: {context}

Generate a comprehensive summary with:
🎯 **Objective** — What problem does this paper address?
🔬 **Methodology** — What approach/technique was used?
📊 **Key Findings** — What were the main results?
💡 **Conclusion** — What are the implications?
🔮 **Future Work** — What do the authors suggest next?""",

            "prerequisites": """Analyze this research paper context and identify prerequisite knowledge:

Context: {context}

Think step-by-step:
1. Identify the paper's domain and sub-field
2. List all technical concepts used
3. For each concept, determine what foundational knowledge is needed
4. Organize from basic → advanced

Provide a structured learning roadmap for an engineering student.""",

            "jargon": """Extract and explain ALL technical terms from this paper context:

Context: {context}

For each term, provide:
- The term itself
- A simple, student-friendly explanation 
- An everyday analogy if possible""",

            "methodology": """Analyze the methodology used in this research paper:

Context: {context}

Explain:
- What method/algorithm was used and why
- Step-by-step breakdown of the approach
- Advantages and limitations of this methodology""",

            "results": """Analyze the results and findings from this paper:

Context: {context}

Cover:
- Key quantitative results and metrics
- Qualitative observations
- How results compare to existing work
- Significance of the findings""",

            "general": """Answer this question about the research paper:

Context: {context}

Question: {query}

Provide a clear, detailed answer based on the paper's content."""
        }

        template = prompts.get(state["query_type"], prompts["general"])
        prompt = ChatPromptTemplate.from_template(template)
        chain = prompt | llm | StrOutputParser()

        result = chain.invoke({
            "context": state["retrieved_context"],
            "query": state["query"]
        })

        return {
            "analysis": result,
            "steps_log": state.get("steps_log", []) + [
                f"🧠 **Step 3 — Analysis Generation**: Generated {state['query_type']} analysis ({len(result)} chars)"
            ]
        }

    def quality_check(state: PaperAnalysisState) -> dict:
        """Check the quality of the generated analysis."""
        prompt = ChatPromptTemplate.from_template(
            """Rate the quality of this analysis on a scale of 1-10.

Query: {query}
Analysis: {analysis}

Consider: completeness, accuracy, clarity, and student-friendliness.
Respond with ONLY a single number between 1-10:"""
        )
        chain = prompt | llm | StrOutputParser()
        score_text = chain.invoke({
            "query": state["query"],
            "analysis": state["analysis"]
        }).strip()

        try:
            score = int(''.join(filter(str.isdigit, score_text[:3])))
            score = min(max(score, 1), 10)
        except (ValueError, IndexError):
            score = 7

        passed = "✅ PASS" if score >= 6 else "❌ FAIL"

        return {
            "quality_score": score,
            "final_output": state["analysis"],
            "steps_log": state.get("steps_log", []) + [
                f"✔️ **Step 4 — Quality Check**: Score {score}/10 ({passed})"
            ]
        }

    def regenerate(state: PaperAnalysisState) -> dict:
        """Regenerate analysis if quality check failed."""
        prompt = ChatPromptTemplate.from_template(
            """The previous analysis was not detailed enough. Provide a significantly 
improved and more comprehensive response.

Context: {context}
Query: {query}
Previous Analysis (to improve upon): {analysis}

Improved Analysis:"""
        )
        chain = prompt | llm | StrOutputParser()
        result = chain.invoke({
            "context": state["retrieved_context"],
            "query": state["query"],
            "analysis": state["analysis"]
        })

        return {
            "analysis": result,
            "final_output": result,
            "steps_log": state.get("steps_log", []) + [
                "🔄 **Step 5 — Regeneration**: Improved analysis generated"
            ]
        }

    # ---- Router Function ----
    def route_after_quality(state: PaperAnalysisState) -> str:
        """Route based on quality score."""
        if state.get("quality_score", 7) < 6:
            return "regenerate"
        return "end"

    # ---- Build the Graph ----
    workflow = StateGraph(PaperAnalysisState)

    # Add nodes
    workflow.add_node("classify_query", classify_query)
    workflow.add_node("retrieve_context", retrieve_context)
    workflow.add_node("generate_analysis", generate_analysis)
    workflow.add_node("quality_check", quality_check)
    workflow.add_node("regenerate", regenerate)

    # Add edges
    workflow.add_edge(START, "classify_query")
    workflow.add_edge("classify_query", "retrieve_context")
    workflow.add_edge("retrieve_context", "generate_analysis")
    workflow.add_edge("generate_analysis", "quality_check")

    # Conditional edge after quality check
    workflow.add_conditional_edges(
        "quality_check",
        route_after_quality,
        {"regenerate": "regenerate", "end": END}
    )
    workflow.add_edge("regenerate", END)

    return workflow.compile()


def run_workflow(compiled_workflow, query, paper_text=""):
    """
    Execute the paper analysis workflow.
    
    Args:
        compiled_workflow: Compiled LangGraph workflow
        query: User's analysis query
        paper_text: Raw paper text (used if no vector store)
    
    Returns:
        Final state with analysis results and step log
    """
    initial_state = {
        "query": query,
        "paper_text": paper_text,
        "query_type": "",
        "retrieved_context": "",
        "analysis": "",
        "quality_score": 0,
        "final_output": "",
        "steps_log": []
    }

    result = compiled_workflow.invoke(initial_state)
    return result


def get_workflow_diagram():
    """Return a Mermaid diagram of the workflow for visualization."""
    return """
graph TD
    A[🚀 START] --> B[📋 Classify Query]
    B --> C[🔍 Retrieve Context]
    C --> D[🧠 Generate Analysis]
    D --> E[✔️ Quality Check]
    E -->|Score ≥ 6/10| F[✅ END - Return Result]
    E -->|Score < 6/10| G[🔄 Regenerate]
    G --> F
    
    style A fill:#667eea,stroke:#333,color:#fff
    style B fill:#7c4dff,stroke:#333,color:#fff
    style C fill:#e040fb,stroke:#333,color:#fff
    style D fill:#00e5ff,stroke:#333,color:#000
    style E fill:#ffd740,stroke:#333,color:#000
    style F fill:#69f0ae,stroke:#333,color:#000
    style G fill:#ff6e40,stroke:#333,color:#fff
"""
