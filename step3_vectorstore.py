# step3_vectorstore.py
# PURPOSE: Store vectors in ChromaDB and search them
# This is the "memory" of your RAG system

import chromadb
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# -------------------------------------------------------
# WHAT IS A VECTOR DATABASE?
# A regular database finds exact matches: WHERE name = 'Arjun'
# A vector database finds SIMILAR matches:
#   "Find me chunks whose MEANING is closest to this query"
#
# ChromaDB stores vectors locally (a folder on your machine)
# No API key, no internet needed — perfect for your use case
# -------------------------------------------------------

def build_vectorstore(chunks, persist_dir="./chroma_db"):
    """
    Takes text chunks → embeds them → stores in ChromaDB
    persist_dir: folder where ChromaDB saves data to disk
    """
    print("Loading embedding model...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    print(f"Building vector store from {len(chunks)} chunks...")

    # Chroma.from_texts does 3 things:
    # 1. Embeds each chunk using the embedding model
    # 2. Stores vectors + original text in ChromaDB
    # 3. Saves to disk at persist_dir
    vectorstore = Chroma.from_texts(
        texts=chunks,
        embedding=embeddings,
        persist_directory=persist_dir
    )

    print(f"Vector store built and saved to '{persist_dir}'")
    return vectorstore


def load_vectorstore(persist_dir="./chroma_db"):
    """Load an existing ChromaDB from disk (don't re-embed everything)"""
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    vectorstore = Chroma(
        persist_directory=persist_dir,
        embedding_function=embeddings
    )
    return vectorstore


def search(vectorstore, query, k=3):
    """
    Find the k most relevant chunks for a query
    k=3 means return top 3 most similar chunks
    """
    results = vectorstore.similarity_search(query, k=k)
    return results


if __name__ == "__main__":
    from step1_chunk import chunk_document, sample_document

    chunks = chunk_document(sample_document)

    # Build and save the vector store
    vectorstore = build_vectorstore(chunks)

    # Test search
    queries = [
        "Who founded Anthropic?",
        "How much funding did Anthropic raise?",
        "What context window does Claude support?",
    ]

    print("\n" + "="*50)
    print("SIMILARITY SEARCH RESULTS")
    print("="*50)

    for query in queries:
        print(f"\nQUERY: {query}")
        results = search(vectorstore, query, k=2)
        for i, doc in enumerate(results):
            print(f"  Result {i+1}: {doc.page_content}")

# -------------------------------------------------------
# WHAT TO NOTICE:
# - ChromaDB creates a folder 'chroma_db/' with files in it
# - The search returns the MOST RELEVANT chunks, not all chunks
# - It understands meaning, not just keywords
#   e.g. "funding" query finds "$7.3 billion" chunk
# -------------------------------------------------------
