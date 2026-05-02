# step5_full_pipeline.py
# PURPOSE: The complete RAG pipeline in one file
# This is what you'd show in an interview or demo

# import os
# import anthropic
# from langchain.text_splitter import RecursiveCharacterTextSplitter
# from langchain_huggingface import HuggingFaceEmbeddings
# from langchain_community.vectorstores import Chroma

# # -------------------------------------------------------
# # COMPLETE RAG PIPELINE
# # Flow: Document → Chunk → Embed → Store → Query → Answer
# # -------------------------------------------------------

# class RAGPipeline:

#     def __init__(self, api_key, persist_dir="./chroma_db"):
#         self.api_key = api_key
#         self.persist_dir = persist_dir
#         self.vectorstore = None

#         print("Loading embedding model...")
#         self.embeddings = HuggingFaceEmbeddings(
#             model_name="sentence-transformers/all-MiniLM-L6-v2"
#         )
#         self.claude = anthropic.Anthropic(api_key=api_key)
#         print("Pipeline ready.")

#     # --------------------------------------------------
#     # STEP 1: INGEST DOCUMENTS
#     # --------------------------------------------------
#     def ingest(self, text, chunk_size=300, chunk_overlap=50):
#         """
#         Takes raw text, chunks it, embeds it, stores in ChromaDB
#         Call this once per document (or set of documents)
#         """
#         print(f"\nIngesting document ({len(text)} characters)...")

#         # Chunk
#         splitter = RecursiveCharacterTextSplitter(
#             chunk_size=chunk_size,
#             chunk_overlap=chunk_overlap
#         )
#         chunks = splitter.split_text(text)
#         print(f"Created {len(chunks)} chunks")

#         # Embed + Store
#         self.vectorstore = Chroma.from_texts(
#             texts=chunks,
#             embedding=self.embeddings,
#             persist_directory=self.persist_dir
#         )
#         print(f"Stored in ChromaDB at '{self.persist_dir}'")
#         return len(chunks)

#     # --------------------------------------------------
#     # STEP 2: RETRIEVE relevant chunks for a query
#     # --------------------------------------------------
#     def retrieve(self, query, k=3):
#         """Find the k most relevant chunks for the query"""
#         if not self.vectorstore:
#             self.vectorstore = Chroma(
#                 persist_directory=self.persist_dir,
#                 embedding_function=self.embeddings
#             )
#         results = self.vectorstore.similarity_search(query, k=k)
#         return results

#     # --------------------------------------------------
#     # STEP 3: GENERATE answer using Claude
#     # --------------------------------------------------
#     def generate(self, query, chunks):
#         """Send query + chunks to Claude, get answer"""
#         context = "\n\n".join([
#             f"[Chunk {i+1}]: {chunk.page_content}"
#             for i, chunk in enumerate(chunks)
#         ])

#         system_prompt = f"""You are a document analysis assistant.
# Answer questions ONLY based on the context below.
# If the answer is not in the context, say: "This information is not available in the provided documents."

# CONTEXT:
# {context}"""

#         response = self.claude.messages.create(
#             model="claude-haiku-4-5-20251001",
#             max_tokens=512,
#             system=system_prompt,
#             messages=[{"role": "user", "content": query}]
#         )
#         return response.content[0].text

#     # --------------------------------------------------
#     # MAIN: Query the pipeline end-to-end
#     # --------------------------------------------------
#     def query(self, user_question, k=3):
#         """
#         Full pipeline:
#         question → retrieve chunks → generate answer
#         """
#         print(f"\nQUESTION: {user_question}")

#         # Retrieve
#         chunks = self.retrieve(user_question, k=k)
#         print(f"Retrieved {len(chunks)} relevant chunks")

#         # Generate
#         answer = self.generate(user_question, chunks)
#         print(f"ANSWER: {answer}")
#         return answer


# # -------------------------------------------------------
# # MULTI-TURN CONVERSATION (Bonus)
# # Shows how to maintain conversation history
# # -------------------------------------------------------
# class RAGChatbot(RAGPipeline):

#     def __init__(self, api_key, persist_dir="./chroma_db"):
#         super().__init__(api_key, persist_dir)
#         self.conversation_history = []  # stores full chat history

#     def chat(self, user_message, k=3):
#         """
#         Multi-turn chat with RAG
#         Remembers previous messages in the conversation
#         """
#         # Retrieve relevant chunks
#         chunks = self.retrieve(user_message, k=k)
#         context = "\n\n".join([c.page_content for c in chunks])

#         # System prompt with context
#         system_prompt = f"""You are a helpful document assistant.
# Answer based on the provided context. Remember the conversation history.
# If information is not in context, say so clearly.

# CONTEXT:
# {context}"""

#         # Add new user message to history
#         self.conversation_history.append({
#             "role": "user",
#             "content": user_message
#         })

#         # Send full history to Claude (Claude has no memory — we pass it all)
#         response = self.claude.messages.create(
#             model="claude-haiku-4-5-20251001",
#             max_tokens=512,
#             system=system_prompt,
#             messages=self.conversation_history  # full history every time
#         )

#         assistant_reply = response.content[0].text

#         # Add Claude's reply to history for next turn
#         self.conversation_history.append({
#             "role": "assistant",
#             "content": assistant_reply
#         })

#         return assistant_reply


# # -------------------------------------------------------
# # RUN THE PIPELINE
# # -------------------------------------------------------
# if __name__ == "__main__":
#     API_KEY = os.getenv("ANTHROPIC_API_KEY", "your-api-key-here")

#     if API_KEY == "your-api-key-here":
#         print("Set your API key: export ANTHROPIC_API_KEY=sk-ant-...")
#         exit(1)

#     # Sample document
#     document = """
#     Anthropic is an AI safety company founded in 2021 by Dario Amodei,
#     Daniela Amodei, and other former OpenAI researchers. The company
#     focuses on building safe and interpretable AI systems.

#     Claude is Anthropic's flagship AI assistant, designed to be helpful,
#     harmless, and honest. Claude supports a 200,000 token context window
#     and is available in multiple versions: Haiku (fast/cheap),
#     Sonnet (balanced), and Opus (most capable).

#     Anthropic has raised $7.3 billion in funding, with major investors
#     including Google and Amazon. The company is headquartered in
#     San Francisco, California.

#     The Claude API is available at api.anthropic.com and requires
#     an API key from console.anthropic.com. Pricing is per token,
#     with Haiku being the most affordable model.
#     """

#     # ---- DEMO 1: Single query pipeline ----
#     print("\n" + "="*60)
#     print("DEMO 1: SINGLE QUERY RAG")
#     print("="*60)

#     rag = RAGPipeline(API_KEY)
#     rag.ingest(document)

#     questions = [
#         "Who founded Anthropic?",
#         "What models does Claude come in?",
#         "What is Anthropic's stock price?",  # Not in doc
#     ]

#     for q in questions:
#         rag.query(q)
#         print()

#     # ---- DEMO 2: Multi-turn chatbot ----
#     print("\n" + "="*60)
#     print("DEMO 2: MULTI-TURN CHATBOT")
#     print("="*60)

#     chatbot = RAGChatbot(API_KEY)
#     chatbot.ingest(document)

#     # Simulate a conversation
#     turns = [
#         "Who founded Anthropic?",
#         "What did they do before that?",          # refers to "they" from previous turn
#         "How much funding has the company raised?",
#     ]

#     for message in turns:
#         print(f"\nUSER: {message}")
#         reply = chatbot.chat(message)
#         print(f"CLAUDE: {reply}")


# step5_ollama_pipeline.py
# Full RAG pipeline — Ollama version
# Only the generate() method changes from Claude version

import ollama
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

class RAGPipelineOllama:

    def __init__(self, model="mistral", persist_dir="./chroma_db"):
        self.model = model
        self.persist_dir = persist_dir
        self.vectorstore = None

        print("Loading embedding model...")
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        print(f"Pipeline ready. Using Ollama model: {model}")

    def ingest(self, text, chunk_size=300, chunk_overlap=50):
        """Identical to Claude version"""
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
        chunks = splitter.split_text(text)
        print(f"Created {len(chunks)} chunks")

        self.vectorstore = Chroma.from_texts(
            texts=chunks,
            embedding=self.embeddings,
            persist_directory=self.persist_dir
        )
        print(f"Stored in ChromaDB")
        return len(chunks)

    def retrieve(self, query, k=3):
        """Identical to Claude version"""
        if not self.vectorstore:
            self.vectorstore = Chroma(
                persist_directory=self.persist_dir,
                embedding_function=self.embeddings
            )
        return self.vectorstore.similarity_search(query, k=k)

    def generate(self, query, chunks):
        """Only this method differs from Claude version"""
        context = "\n\n".join([
            f"[Chunk {i+1}]: {chunk.page_content}"
            for i, chunk in enumerate(chunks)
        ])

        response = ollama.chat(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": f"""You are a document assistant.
Answer ONLY from the context below.
If not found say: This information is not in the documents.

CONTEXT:
{context}"""
                },
                {
                    "role": "user",
                    "content": query
                }
            ]
        )
        return response["message"]["content"]

    def query(self, question, k=3):
        """Full pipeline — identical interface to Claude version"""
        print(f"\nQUESTION: {question}")
        chunks = self.retrieve(question, k=k)
        answer = self.generate(question, chunks)
        print(f"ANSWER: {answer}")
        return answer


if __name__ == "__main__":
    document = """
    Anthropic is an AI safety company founded in 2021 by Dario Amodei,
    Daniela Amodei, and other former OpenAI researchers.

    Claude is Anthropic's flagship AI assistant, designed to be helpful,
    harmless, and honest. Claude supports a 200,000 token context window
    and is available in multiple versions: Haiku, Sonnet, and Opus.

    Anthropic has raised 7.3 billion dollars in funding from investors
    including Google and Amazon. Headquartered in San Francisco.
    """

    rag = RAGPipelineOllama(model="mistral")
    rag.ingest(document)

    rag.query("Who founded Anthropic?")
    rag.query("What models does Claude come in?")
    rag.query("What is Anthropic's stock price?")  # not in doc