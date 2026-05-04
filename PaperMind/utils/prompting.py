"""
E01 + E02: Prompting Techniques
================================
E01 - Basic Prompting: Zero-shot summarization, Q&A, TL;DR
E02 - Advanced Prompting: Chain-of-Thought, Few-Shot Learning
"""

import os
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate
from langchain_core.output_parsers import StrOutputParser


def get_llm(temperature=0.3, model="llama-3.3-70b-versatile"):
    """Initialize the Groq LLM."""
    return ChatGroq(
        model=model,
        temperature=temperature,
        api_key=os.getenv("GROQ_API_KEY")
    )


# ==================== E01: BASIC PROMPTING ====================

def basic_summarize(llm, text):
    """E01: Zero-shot summarization."""
    prompt = ChatPromptTemplate.from_template(
        """You are an academic research assistant. Summarize the following research paper 
text in clear, simple language that an engineering student can easily understand.

Research Paper Text:
{text}

Provide a well-structured summary with these sections:
- **🎯 Objective**: What the paper aims to achieve
- **🔬 Methodology**: How they approached the problem
- **📊 Key Findings**: Main results and observations
- **💡 Conclusion**: What they concluded and future implications"""
    )
    chain = prompt | llm | StrOutputParser()
    return chain.invoke({"text": text})


def basic_qa(llm, question, context=""):
    """E01: Zero-shot Q&A about research content."""
    prompt = ChatPromptTemplate.from_template(
        """You are a helpful research assistant. Answer the question based on the 
provided context from a research paper. Keep your answer clear and student-friendly.

Context: {context}

Question: {question}

Answer:"""
    )
    chain = prompt | llm | StrOutputParser()
    return chain.invoke({"question": question, "context": context})


def basic_tldr(llm, text):
    """E01: Zero-shot TL;DR — Explain Like I'm 5."""
    prompt = ChatPromptTemplate.from_template(
        """Explain the following research paper text as if you're explaining it to 
someone with no technical background. Use simple words, everyday analogies, 
and absolutely no jargon.

Research Paper Text:
{text}

🧒 Simple Explanation:"""
    )
    chain = prompt | llm | StrOutputParser()
    return chain.invoke({"text": text})


# ==================== E02: ADVANCED PROMPTING ====================

def chain_of_thought_prerequisites(llm, text):
    """E02: CoT prompting to extract prerequisite knowledge."""
    prompt = ChatPromptTemplate.from_template(
        """You are an expert academic advisor helping engineering students.
Analyze this research paper and identify ALL prerequisite knowledge needed.

Research Paper Text:
{text}

Let's think through this step by step:

**Step 1 — Identify the Domain:** What field(s) does this paper belong to?

**Step 2 — Core Concepts:** What are the key technical concepts and methods used?

**Step 3 — Foundation Knowledge:** For each concept, what foundational 
knowledge must the reader already have?

**Step 4 — Learning Path:** Organize prerequisites from basic to advanced, 
creating a learning roadmap.

**Step 5 — Resources:** Suggest specific topics, courses, or materials to study first.

📚 Complete Prerequisites Analysis:"""
    )
    chain = prompt | llm | StrOutputParser()
    return chain.invoke({"text": text})


def chain_of_thought_analyze(llm, text, question):
    """E02: CoT analysis of a specific research question."""
    prompt = ChatPromptTemplate.from_template(
        """You are a research paper analyst. Answer the question using 
detailed step-by-step reasoning. Show your thought process clearly.

Paper Text:
{text}

Question: {question}

Let me analyze this step by step:

**Step 1 — Understanding the Question:** What exactly is being asked?

**Step 2 — Finding Evidence:** What relevant information exists in the paper?

**Step 3 — Analysis:** How do these pieces connect?

**Step 4 — Synthesis:** Drawing conclusions from the evidence...

🎯 Final Answer:"""
    )
    chain = prompt | llm | StrOutputParser()
    return chain.invoke({"text": text, "question": question})


def few_shot_jargon_buster(llm, text):
    """E02: Few-shot prompting to extract and explain technical jargon."""
    examples = [
        {
            "input": "We employed a Convolutional Neural Network with batch normalization and dropout regularization for feature extraction from spectrograms.",
            "output": """📖 **Technical Terms Explained:**

1. **Convolutional Neural Network (CNN)** — A type of AI model inspired by how our brain processes images. It scans small sections of data to find patterns, like looking through a magnifying glass across a photo.

2. **Batch Normalization** — A trick to help the AI learn faster and more reliably. Think of it like auto-adjusting brightness on a camera so every photo comes out clear.

3. **Dropout Regularization** — Randomly turning off parts of the AI during training so it doesn't memorize the data. Like studying with different groups to get well-rounded knowledge.

4. **Feature Extraction** — Identifying the important characteristics from data. Like describing a person by their height, hair color, and eye color.

5. **Spectrograms** — Visual pictures of sound showing frequencies over time. Imagine seeing music as a colorful heatmap instead of hearing it."""
        },
        {
            "input": "The transformer model uses multi-head self-attention to capture long-range dependencies in sequential data.",
            "output": """📖 **Technical Terms Explained:**

1. **Transformer Model** — A modern AI architecture that processes all parts of the input simultaneously (not one word at a time). Like reading an entire page at once instead of word by word.

2. **Multi-Head Self-Attention** — The model looks at data from multiple perspectives at the same time. Like having 8 students each reading the same paragraph but looking for different things (grammar, meaning, tone, etc.).

3. **Long-Range Dependencies** — Connections between data points that are far apart. In "The cat, which sat on the warm mat in the living room, was fluffy" — "cat" and "fluffy" are connected despite being far apart.

4. **Sequential Data** — Data that has an order, like words in a sentence or stock prices over time."""
        }
    ]

    example_prompt = ChatPromptTemplate.from_messages([
        ("human", "Extract and explain technical terms from this text:\n{input}"),
        ("ai", "{output}")
    ])

    few_shot_prompt = FewShotChatMessagePromptTemplate(
        example_prompt=example_prompt,
        examples=examples,
    )

    final_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a jargon buster for engineering students. Extract EVERY technical term from the given text and explain each one in simple, student-friendly language with real-world analogies. Format each term with its explanation clearly."),
        few_shot_prompt,
        ("human", "Extract and explain technical terms from this text:\n{input}")
    ])

    chain = final_prompt | llm | StrOutputParser()
    return chain.invoke({"input": text})


def few_shot_difficulty_rater(llm, text):
    """E02: Few-shot prompting to rate paper difficulty."""
    examples = [
        {
            "input": "We present a novel architecture combining transformers with graph neural networks for molecular property prediction using self-supervised pre-training on unlabeled data.",
            "output": """📊 **Difficulty Assessment:**

- **Level**: ⭐⭐⭐⭐ Advanced (4/5)
- **Core Topics**: Deep Learning, Graph Theory, Self-Supervised Learning, Chemistry
- **Prerequisites**: Neural Networks, Attention Mechanisms, Graph Theory basics
- **Estimated Reading Time**: 3-4 hours with reference lookups
- **Best For**: Graduate students or advanced undergrads with ML background
- **💡 Tip**: Study Transformers and GNNs separately before attempting this paper."""
        },
        {
            "input": "We implemented a linear regression model to predict house prices based on features like area, bedrooms, and location using gradient descent optimization.",
            "output": """📊 **Difficulty Assessment:**

- **Level**: ⭐ Beginner (1/5)
- **Core Topics**: Linear Regression, Gradient Descent, Feature Engineering
- **Prerequisites**: Basic Statistics, Python Programming
- **Estimated Reading Time**: 30-45 minutes
- **Best For**: Anyone starting their ML journey
- **💡 Tip**: Great first paper! Try implementing the code yourself."""
        }
    ]

    example_prompt = ChatPromptTemplate.from_messages([
        ("human", "Rate the difficulty of this research paper:\n{input}"),
        ("ai", "{output}")
    ])

    few_shot_prompt = FewShotChatMessagePromptTemplate(
        example_prompt=example_prompt,
        examples=examples,
    )

    final_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an academic paper difficulty rater helping engineering students decide what to read. Rate papers on a 1-5 star scale and provide helpful context."),
        few_shot_prompt,
        ("human", "Rate the difficulty of this research paper:\n{input}")
    ])

    chain = final_prompt | llm | StrOutputParser()
    return chain.invoke({"input": text})


def few_shot_flashcard_generator(llm, text):
    """E02: Few-shot prompting to generate study flashcards."""
    examples = [
        {
            "input": "Backpropagation is an algorithm used to train neural networks by computing gradients of the loss function with respect to each weight using the chain rule.",
            "output": """🎴 **Study Flashcards:**

**Card 1**
- **Q:** What is Backpropagation?
- **A:** An algorithm that trains neural networks by calculating how much each weight contributed to the error, then adjusting weights to reduce that error.

**Card 2**
- **Q:** What mathematical rule does backpropagation use?
- **A:** The Chain Rule from calculus — it breaks down complex derivatives into simpler, chained computations.

**Card 3**
- **Q:** What does backpropagation compute?
- **A:** Gradients of the loss function with respect to each weight in the network."""
        }
    ]

    example_prompt = ChatPromptTemplate.from_messages([
        ("human", "Generate study flashcards from this text:\n{input}"),
        ("ai", "{output}")
    ])

    few_shot_prompt = FewShotChatMessagePromptTemplate(
        example_prompt=example_prompt,
        examples=examples,
    )

    final_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a study flashcard generator. Create concise Q&A flashcards from research paper content. Each card should test one concept. Make answers brief but complete."),
        few_shot_prompt,
        ("human", "Generate study flashcards from this text:\n{input}")
    ])

    chain = final_prompt | llm | StrOutputParser()
    return chain.invoke({"input": text})
