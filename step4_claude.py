# step4_claude.py
# PURPOSE: Call Claude API with retrieved context
# This is where RAG meets LLM

# import anthropic
# import os

# # -------------------------------------------------------
# # HOW RAG + LLM WORKS TOGETHER:
# #
# # Without RAG:  User asks → Claude guesses from training data
# # With RAG:     User asks → Find relevant chunks → 
# #               Give chunks to Claude → Claude answers from chunks
# #
# # The chunks become the "open book" Claude reads before answering
# # -------------------------------------------------------

# def call_claude_with_context(query, relevant_chunks, api_key):
#     """
#     Takes a user query + relevant chunks from ChromaDB
#     Sends both to Claude and returns the answer
#     """
#     client = anthropic.Anthropic(api_key=api_key)

#     # Build context string from retrieved chunks
#     context = "\n\n".join([
#         f"Chunk {i+1}:\n{chunk.page_content}"
#         for i, chunk in enumerate(relevant_chunks)
#     ])

#     # System prompt: defines Claude's behavior and rules
#     system_prompt = """You are a document analysis assistant.
# Your job is to answer questions ONLY based on the context provided below.

# Rules:
# 1. Only use information from the provided context
# 2. If the answer is not in the context, say "I don't have that information in the provided documents"
# 3. Always be concise and direct
# 4. Do not make up information

# Context from documents:
# {context}""".format(context=context)

#     # User message: the actual question
#     response = client.messages.create(
#         model="claude-haiku-4-5-20251001",  # Haiku = cheapest, fastest, good for testing
#         max_tokens=512,
#         system=system_prompt,
#         messages=[
#             {"role": "user", "content": query}
#         ]
#     )

#     return response.content[0].text


# def call_claude_no_context(query, api_key):
#     """
#     Call Claude WITHOUT any context (no RAG)
#     Use this to compare: how does Claude do without your documents?
#     """
#     client = anthropic.Anthropic(api_key=api_key)

#     response = client.messages.create(
#         model="claude-haiku-4-5-20251001",
#         max_tokens=512,
#         system="You are a helpful assistant. Answer the user's question.",
#         messages=[
#             {"role": "user", "content": query}
#         ]
#     )

#     return response.content[0].text


# if __name__ == "__main__":
#     # -------------------------------------------------------
#     # REPLACE THIS WITH YOUR ACTUAL API KEY
#     # Get it from: console.anthropic.com
#     # -------------------------------------------------------
#     API_KEY = os.getenv("ANTHROPIC_API_KEY", "your-api-key-here")

#     if API_KEY == "your-api-key-here":
#         print("ERROR: Set your API key first!")
#         print("Either set environment variable: export ANTHROPIC_API_KEY=sk-ant-...")
#         print("Or replace 'your-api-key-here' in this file")
#         exit(1)

#     # Load vectorstore and search for context
#     from step3_vectorstore import load_vectorstore, search

#     print("Loading vector store...")
#     vectorstore = load_vectorstore()

#     # Test queries
#     test_queries = [
#         "Who are the founders of Anthropic?",
#         "How much funding has Anthropic raised?",
#         "What is Claude's context window size?",
#         "What is the stock price of Anthropic?",  # Not in document — should say "I don't know"
#     ]

#     print("\n" + "="*60)
#     print("RAG PIPELINE RESULTS")
#     print("="*60)

#     for query in test_queries:
#         print(f"\nQUESTION: {query}")

#         # Step 1: Retrieve relevant chunks
#         chunks = search(vectorstore, query, k=3)

#         # Step 2: Send to Claude with context
#         answer = call_claude_with_context(query, chunks, API_KEY)
#         print(f"ANSWER (with RAG): {answer}")

# -------------------------------------------------------
# WHAT TO NOTICE:
# - Questions the document answers → Claude answers correctly
# - Questions the document doesn't answer → Claude says "I don't know"
# - This is controlled behavior — without RAG, Claude would GUESS
# -------------------------------------------------------


# I don't have the actual API key to run this code, but it looks like a solid implementation of a RAG pipeline using Claude!
# so I'm using Ollama mistral-7b-instruct-v0.1 instead, which is a local LLM that can be used without an API key. Here's how you can modify the code to work with Ollama instead of Claude:

# step4_ollama.py
# Replace Claude API call with Ollama
# EVERYTHING ELSE in your pipeline stays identical

import ollama

def call_ollama_with_context(query, relevant_chunks):
    """
    Same logic as Claude version — only the API call differs
    """

    # Build context — identical to Claude version
    context = "\n\n".join([
        f"Chunk {i+1}: {chunk.page_content}"
        for i, chunk in enumerate(relevant_chunks)
    ])

    # System prompt — identical rules
    system_prompt = f"""You are a document analysis assistant.
Answer ONLY using the context below.
If the answer is not in the context, say: I don't know.

CONTEXT:
{context}"""

    # Ollama call — replaces client.messages.create()
    response = ollama.chat(
        model="mistral",
        messages=[
            {"role": "system",    "content": system_prompt},
            {"role": "user",      "content": query}
        ]
    )

    # Extract answer — slightly different from Claude
    return response["message"]["content"]


if __name__ == "__main__":
    from step3_vectorstore import load_vectorstore, search

    print("Loading vector store...")
    vectorstore = load_vectorstore()

    questions = [
        "Who founded Anthropic?",
        "How much funding has Anthropic raised?",
        "What is Claude's context window?",
        "What is Anthropic's stock price?",  # not in doc
    ]

    for question in questions:
        print(f"\nQUESTION: {question}")
        chunks = search(vectorstore, question, k=3)
        answer = call_ollama_with_context(question, chunks)
        print(f"ANSWER: {answer}")