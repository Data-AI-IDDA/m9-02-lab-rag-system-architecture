import json
import chromadb
from ollama import chat, embed

# -----------------------------
# Load and index knowledge base
# -----------------------------

with open("knowledge_base.json", "r", encoding="utf-8") as f:
    knowledge_base = json.load(f)

client = chromadb.Client()

collection = client.get_or_create_collection(
    name="knowledge_base"
)

# Each entry is already a sensible chunk.
# If these were large documents, we would split them into smaller chunks
# to improve retrieval quality and avoid embedding huge texts.

for item in knowledge_base:
    embedding = embed(
        model="nomic-embed-text",
        input=item["text"]
    )["embeddings"][0]

    collection.add(
        ids=[item["id"]],
        documents=[item["text"]],
        embeddings=[embedding],
        metadatas=[{"source": item["source"]}]
    )

print("Knowledge base indexed.\n")


# -----------------------------
# RAG function
# -----------------------------

def ask_rag(question, top_k=3):

    query_embedding = embed(
        model="nomic-embed-text",
        input=question
    )["embeddings"][0]

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )

    docs = results["documents"][0]
    metadata = results["metadatas"][0]

    print("=" * 60)
    print("QUESTION:")
    print(question)

    print("\nRETRIEVED SOURCES:")

    context = ""

    for doc, meta in zip(docs, metadata):
        source = meta["source"]

        print(f"- {source}")

        context += f"\nSource: {source}\n"
        context += f"Passage: {doc}\n"

    prompt = f"""
You are a RAG assistant.

Answer ONLY using the provided context.

If the answer is not present in the context, reply exactly:
"I don't know"

Always include source citations.

Context:
{context}

Question:
{question}
"""

    response = chat(
        model="llama3.2:3b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    answer = response.message.content

    print("\nANSWER:")
    print(answer)
    print()

    return answer


# -----------------------------
# Required questions
# -----------------------------

ask_rag("How long do I have to get a full refund?")

ask_rag("How do I reset my password?")

ask_rag("What is the company's stock price today?") 