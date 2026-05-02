# step2_embed.py
# PURPOSE: Convert text chunks into vectors (numbers)
# This is what makes semantic search possible

from langchain_huggingface import HuggingFaceEmbeddings

# -------------------------------------------------------
# WHAT IS AN EMBEDDING?
# Text → list of numbers (a vector)
# Similar meaning = similar numbers = close in vector space
#
# Example:
#   "dog"    → [0.21, -0.54, 0.87, ...]  (384 numbers)
#   "puppy"  → [0.23, -0.51, 0.85, ...]  ← very close!
#   "invoice"→ [0.91,  0.12, -0.33, ...] ← far away
# -------------------------------------------------------

def load_embedding_model():
    """
    all-MiniLM-L6-v2 is the standard go-to free embedding model.
    - Small (80MB)
    - Fast
    - Produces 384-dimensional vectors
    - Downloads automatically on first run
    """
    print("Loading embedding model (downloads ~80MB on first run)...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    print("Model loaded.")
    return embeddings


def embed_chunks(chunks, embeddings):
    """Convert each text chunk into a vector"""
    vectors = embeddings.embed_documents(chunks)
    return vectors


def embed_query(query, embeddings):
    """Convert a single query into a vector (for searching)"""
    vector = embeddings.embed_query(query)
    return vector


if __name__ == "__main__":
    # Reuse chunks from step 1
    from step1_chunk import chunk_document, sample_document

    chunks = chunk_document(sample_document)
    embeddings = load_embedding_model()

    # Embed all chunks
    vectors = embed_chunks(chunks, embeddings)

    print(f"\nNumber of chunks embedded: {len(vectors)}")
    print(f"Each vector has {len(vectors[0])} dimensions")
    print(f"\nFirst chunk: '{chunks[0][:60]}...'")
    print(f"Its vector (first 5 numbers): {vectors[0][:5]}")

    # Show similarity between a query and chunks
    query = "Who founded Anthropic?"
    query_vector = embed_query(query, embeddings)
    print(f"\nQuery: '{query}'")
    print(f"Query vector (first 5 numbers): {query_vector[:5]}")

# -------------------------------------------------------
# WHAT TO NOTICE:
# - Each chunk becomes a list of 384 numbers
# - The numbers themselves mean nothing to humans
# - But similar text produces similar number patterns
# - ChromaDB uses these numbers to find similar chunks
# -------------------------------------------------------
