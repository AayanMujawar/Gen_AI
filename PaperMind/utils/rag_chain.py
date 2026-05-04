"""
E04: RAG-Based Question Answering Chat System
==============================================
Implements a Retrieval-Augmented Generation chain 
with conversational memory for paper Q&A.
"""

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain, create_history_aware_retriever
from langchain_core.messages import HumanMessage, AIMessage


def format_docs(docs):
    """Format retrieved documents into a single string."""
    return "\n\n---\n\n".join([
        f"[Source: Page {doc.metadata.get('page', 'N/A')}]\n{doc.page_content}"
        for doc in docs
    ])


def create_rag_chain(llm, retriever):
    """
    Create a RAG chain with history-aware retrieval.
    
    Args:
        llm: LangChain LLM instance
        retriever: Vector store retriever
    
    Returns:
        RAG chain that handles chat history
    """
    # Step 1: Contextualize question based on chat history
    contextualize_prompt = ChatPromptTemplate.from_messages([
        ("system", """Given the chat history and the latest user question, 
reformulate the question to be standalone (understandable without chat history). 
Do NOT answer the question, just reformulate it if needed. 
If it's already standalone, return it as is."""),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}")
    ])

    history_aware_retriever = create_history_aware_retriever(
        llm, retriever, contextualize_prompt
    )

    # Step 2: Answer question using retrieved context
    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", """You are PaperMind — an AI research paper assistant for engineering students.
Answer the question based ONLY on the provided context from the research paper.

Rules:
- Be clear, accurate, and student-friendly
- If the answer isn't in the context, say "I couldn't find this information in the uploaded paper"
- Use bullet points and formatting for readability
- Reference specific sections/pages when possible
- Explain technical terms simply

Context from the paper:
{context}"""),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}")
    ])

    question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
    rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)

    return rag_chain


def create_simple_rag_chain(llm, retriever):
    """
    Create a simple RAG chain without chat history.
    Good for single-question evaluations.
    """
    prompt = ChatPromptTemplate.from_template(
        """Answer the question based on the provided context from a research paper.
Be accurate, clear, and student-friendly.

Context:
{context}

Question: {question}

Answer:"""
    )

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain


def get_rag_response(rag_chain, question, chat_history=None):
    """
    Get a response from the RAG chain.
    
    Args:
        rag_chain: The RAG chain
        question: User's question
        chat_history: List of (human, ai) message tuples
    
    Returns:
        Dictionary with 'answer' and 'context' (source documents)
    """
    if chat_history is None:
        chat_history = []

    # Convert chat history to LangChain message format
    messages = []
    for human_msg, ai_msg in chat_history:
        messages.append(HumanMessage(content=human_msg))
        messages.append(AIMessage(content=ai_msg))

    response = rag_chain.invoke({
        "input": question,
        "chat_history": messages
    })

    return {
        "answer": response["answer"],
        "source_documents": response.get("context", [])
    }
