# step1_chunk.py
# PURPOSE: Load a document and break it into chunks
# This is the FIRST step of every RAG pipeline

from langchain.text_splitter import RecursiveCharacterTextSplitter

# -------------------------------------------------------
# WHAT IS CHUNKING?
# LLMs have context limits. You can't feed a 100-page doc.
# So we break it into small overlapping pieces (chunks).
# -------------------------------------------------------

# Sample document (replace this with any real text or PDF content)
sample_document = """
Anthropic is an AI safety company founded in 2021.
It was founded by Dario Amodei, Daniela Amodei, and other former OpenAI researchers.
The company focuses on building safe and interpretable AI systems.

Claude is Anthropic's flagship AI assistant.
Claude is designed to be helpful, harmless, and honest.
It is available via API and through claude.ai.

Anthropic raised $7.3 billion in funding as of 2024.
The company is headquartered in San Francisco, California.
Major investors include Google and Amazon.

Claude supports a 200,000 token context window.
This allows Claude to process very long documents in a single call.
Claude is available in multiple versions: Haiku, Sonnet, and Opus.
"""

def chunk_document(text, chunk_size=300, chunk_overlap=50):
    """
    RecursiveCharacterTextSplitter splits text in this priority order:
    1. Double newline (paragraphs)  ← tries this first
    2. Single newline
    3. Space
    4. Character by character       ← last resort

    chunk_size    = max characters per chunk
    chunk_overlap = how many characters to repeat between chunks
                    (so context isn't lost at boundaries)
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,  # count by characters (not tokens)
    )

    chunks = splitter.split_text(text)
    return chunks


if __name__ == "__main__":
    chunks = chunk_document(sample_document)

    print(f"Original document: {len(sample_document)} characters")
    print(f"Total chunks created: {len(chunks)}")
    print("-" * 50)

    for i, chunk in enumerate(chunks):
        print(f"\nCHUNK {i+1} ({len(chunk)} chars):")
        print(chunk)
        print("-" * 30)

# -------------------------------------------------------
# WHAT TO NOTICE WHEN YOU RUN THIS:
# - Each chunk is a small, readable piece
# - Some words/sentences appear in TWO chunks (that's the overlap)
# - Overlap ensures no sentence is cut off without context
# -------------------------------------------------------
