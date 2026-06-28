import json
import chromadb
from sentence_transformers import SentenceTransformer
from ollama import chat


def load_knowledge_base(file_path):
    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)

# The knowledge base is already split into meaningful chunks.
# If these were long documents (PDFs, books, etc.),
# they would need to be split into smaller chunks before creating embeddings.

def index_documents(collection, knowledge, embedding_model):

    for item in knowledge:

        embedding = embedding_model.encode(item["text"]).tolist()

        collection.add(
            ids=[item["id"]],
            documents=[item["text"]],
            embeddings=[embedding],
            metadatas=[
                {
                    "source": item["source"]
                }
            ]
        )

def retrieve_documents(collection, question, embedding_model, n_results=3):

    question_embedding = embedding_model.encode(question).tolist()

    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=n_results
    )

    return results

def build_prompt(question, results):

    documents = results["documents"][0]
    sources = results["metadatas"][0]

    context = ""

    for doc, source in zip(documents, sources):
        context += f"Source: {source['source']}\n"
        context += f"{doc}\n\n"

    prompt = f"""
You are a helpful assistant.

Use ONLY the information provided in the context below.
Do NOT use your own knowledge.
If the answer is not explicitly stated in the context, reply exactly:

I don't know.

Context:
{context}

Question:
{question}

Provide a concise answer and include the source(s) you used.
"""

    return prompt

def generate_answer(prompt):

    response = chat(
        model="llama3.2:3b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response.message.content


def main():

    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

    client = chromadb.Client()

    collection = client.create_collection(name="knowledge_base")

    knowledge = load_knowledge_base("knowledge_base.json")

    index_documents(collection, knowledge, embedding_model)

    print("Knowledge base indexed successfully!")

    questions = [
        "How long do I have to get a full refund?",
        "How do I reset my password?",
        "What is the company's stock price today?"
    ]

    for question in questions:

        print("\n" + "=" * 70)
        print(f"Question: {question}\n")

        results = retrieve_documents(
            collection,
            question,
            embedding_model
        )

        print("Retrieved Sources:")

        documents = results["documents"][0]
        sources = results["metadatas"][0]

        for i, (doc, source) in enumerate(zip(documents, sources), start=1):
            print(f"\nResult {i}")
            print(f"Source: {source['source']}")
            print(doc)

        prompt = build_prompt(question, results)

        answer = generate_answer(prompt)

        print("\nGenerated Answer:")
        print(answer)


if __name__ == "__main__":
    main()