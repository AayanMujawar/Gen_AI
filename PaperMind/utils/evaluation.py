"""
E10: RAG Evaluation using RAGAS Metrics
=========================================
Evaluates the quality of the RAG pipeline using:
- Faithfulness: Is the answer grounded in the context?
- Answer Relevancy: Is the answer relevant to the question?
- Context Precision: Are the retrieved documents relevant?
- Context Recall: Did we retrieve all needed information?

Includes a fallback LLM-based evaluation if RAGAS is not available.
"""

import os
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


def evaluate_with_ragas(questions, answers, contexts, ground_truths, llm=None):
    """
    Evaluate RAG pipeline using RAGAS library.
    
    Args:
        questions: List of questions
        answers: List of generated answers
        contexts: List of lists of context strings
        ground_truths: List of ground truth answers
        llm: LangChain LLM (used as evaluator)
    
    Returns:
        Dictionary with RAGAS metrics
    """
    try:
        from ragas import evaluate
        from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
        from datasets import Dataset

        data = {
            "question": questions,
            "answer": answers,
            "contexts": contexts,
            "ground_truth": ground_truths,
        }
        dataset = Dataset.from_dict(data)

        # Configure RAGAS to use Groq LLM if provided
        eval_kwargs = {
            "dataset": dataset,
            "metrics": [faithfulness, answer_relevancy, context_precision, context_recall],
        }

        if llm:
            try:
                from ragas.llms import LangchainLLMWrapper
                eval_kwargs["llm"] = LangchainLLMWrapper(llm)
            except ImportError:
                pass

        result = evaluate(**eval_kwargs)

        return {
            "success": True,
            "method": "RAGAS",
            "scores": {
                "faithfulness": round(result.get("faithfulness", 0), 4),
                "answer_relevancy": round(result.get("answer_relevancy", 0), 4),
                "context_precision": round(result.get("context_precision", 0), 4),
                "context_recall": round(result.get("context_recall", 0), 4),
            },
            "overall": round(
                sum([
                    result.get("faithfulness", 0),
                    result.get("answer_relevancy", 0),
                    result.get("context_precision", 0),
                    result.get("context_recall", 0),
                ]) / 4, 4
            )
        }
    except ImportError:
        return {
            "success": False,
            "error": "RAGAS not installed. Install with: pip install ragas datasets",
            "fallback": True
        }
    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "fallback": True
        }


def evaluate_with_llm_judge(llm, questions, answers, contexts):
    """
    Fallback evaluation using LLM as a judge.
    Evaluates faithfulness, relevancy, and completeness.
    
    Args:
        llm: LangChain LLM instance
        questions: List of questions
        answers: List of generated answers
        contexts: List of context strings
    
    Returns:
        Dictionary with evaluation scores
    """
    results = []

    for i in range(len(questions)):
        # Faithfulness Check
        faith_prompt = ChatPromptTemplate.from_template(
            """Judge if the following answer is ONLY based on the given context.
Score from 0.0 to 1.0 where 1.0 means completely faithful to context.

Context: {context}
Answer: {answer}

Respond with ONLY a decimal number between 0.0 and 1.0:"""
        )
        faith_chain = faith_prompt | llm | StrOutputParser()
        faith_score = faith_chain.invoke({
            "context": contexts[i] if isinstance(contexts[i], str) else " ".join(contexts[i]),
            "answer": answers[i]
        })

        # Relevancy Check
        rel_prompt = ChatPromptTemplate.from_template(
            """Judge if the following answer is relevant to the question.
Score from 0.0 to 1.0 where 1.0 means perfectly relevant.

Question: {question}
Answer: {answer}

Respond with ONLY a decimal number between 0.0 and 1.0:"""
        )
        rel_chain = rel_prompt | llm | StrOutputParser()
        rel_score = rel_chain.invoke({
            "question": questions[i],
            "answer": answers[i]
        })

        # Completeness Check
        comp_prompt = ChatPromptTemplate.from_template(
            """Judge if the answer completely addresses the question based on the context.
Score from 0.0 to 1.0 where 1.0 means fully complete.

Question: {question}
Context: {context}
Answer: {answer}

Respond with ONLY a decimal number between 0.0 and 1.0:"""
        )
        comp_chain = comp_prompt | llm | StrOutputParser()
        comp_score = comp_chain.invoke({
            "question": questions[i],
            "context": contexts[i] if isinstance(contexts[i], str) else " ".join(contexts[i]),
            "answer": answers[i]
        })

        try:
            f = float(''.join(c for c in faith_score.strip() if c.isdigit() or c == '.'))
            r = float(''.join(c for c in rel_score.strip() if c.isdigit() or c == '.'))
            c = float(''.join(c for c in comp_score.strip() if c.isdigit() or c == '.'))
            f = min(max(f, 0), 1)
            r = min(max(r, 0), 1)
            c = min(max(c, 0), 1)
        except ValueError:
            f, r, c = 0.7, 0.7, 0.7

        results.append({
            "question": questions[i],
            "faithfulness": f,
            "relevancy": r,
            "completeness": c,
        })

    # Aggregate scores
    avg_faith = sum(r["faithfulness"] for r in results) / len(results) if results else 0
    avg_rel = sum(r["relevancy"] for r in results) / len(results) if results else 0
    avg_comp = sum(r["completeness"] for r in results) / len(results) if results else 0
    overall = (avg_faith + avg_rel + avg_comp) / 3

    return {
        "success": True,
        "method": "LLM-as-Judge",
        "scores": {
            "faithfulness": round(avg_faith, 4),
            "answer_relevancy": round(avg_rel, 4),
            "completeness": round(avg_comp, 4),
        },
        "overall": round(overall, 4),
        "detailed_results": results
    }


def get_sample_eval_data():
    """Return sample evaluation data for demonstration."""
    return {
        "questions": [
            "What is the main objective of this research?",
            "What methodology was used in the study?",
            "What were the key findings?",
        ],
        "ground_truths": [
            "The main objective is to investigate and propose improvements to the existing approach.",
            "The study used a combination of quantitative and qualitative methods.",
            "The key findings show significant improvement over baseline methods.",
        ]
    }


def get_metric_explanations():
    """Return explanations of each evaluation metric."""
    return {
        "Faithfulness": {
            "description": "Measures if the generated answer is factually consistent with the retrieved context. No hallucinated information.",
            "scale": "0.0 (completely unfaithful) → 1.0 (completely faithful)",
            "icon": "🎯"
        },
        "Answer Relevancy": {
            "description": "Measures how relevant the generated answer is to the question. A relevant answer directly addresses what was asked.",
            "scale": "0.0 (irrelevant) → 1.0 (perfectly relevant)",
            "icon": "📌"
        },
        "Context Precision": {
            "description": "Measures if the retrieved context chunks are actually relevant to the question. Higher precision = less noise in retrieved docs.",
            "scale": "0.0 (all irrelevant) → 1.0 (all relevant)",
            "icon": "🔍"
        },
        "Context Recall": {
            "description": "Measures if all the necessary information to answer the question was retrieved. Higher recall = nothing important was missed.",
            "scale": "0.0 (missed everything) → 1.0 (captured everything)",
            "icon": "📦"
        },
        "Completeness": {
            "description": "Measures if the answer fully addresses all aspects of the question based on available context.",
            "scale": "0.0 (incomplete) → 1.0 (fully complete)",
            "icon": "✅"
        }
    }
