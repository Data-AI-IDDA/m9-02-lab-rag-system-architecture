import os
import json
import chromadb
from chromadb.utils import embedding_functions
from google import genai

# Configuration constants
KB_PATH = "knowledge_base.json"
CHROMA_DIR = "./chroma_store"
COLLECTION_NAME = "handbook_kb"
GEMINI_MODEL = "gemini-2.0-flash"

def build_index() -> chromadb.Collection:
    """
    Loads knowledge_base.json, embeds each passage, and adds it to Chroma.
    
    NOTE ON CHUNKING FULL DOCUMENTS:
    In this lab, the entries in knowledge_base.json are already pre-split into 
    short, single-topic paragraphs, allowing us to embed them directly. 
    However, if we were working with full, multi-page documents, chunking would be necessary:
    1. Embedding models compress text into a fixed-size vector. Long text dilutes semantic 
       precision, causing specific details to get lost.
    2. Large unchunked files easily overflow the LLM context window budget.
    3. Fine-grained chunks ensure retrieval brings back only the exact relevant paragraph, 
       keeping the generation prompt tight and inline citations highly specific.
    """
    if not os.path.exists(KB_PATH):
        raise FileNotFoundError(f"Missing base data file: {KB_PATH}")
        
    with open(KB_PATH, "r", encoding="utf-8") as f:
        kb_data = json.load(f)

    # Initialize persistent storage client
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    embed_fn = embedding_functions.DefaultEmbeddingFunction()

    # Reset collection to avoid duplicate entry IDs across multiple runs
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME, 
        embedding_function=embed_fn
    )

    # Extract payloads for batch upsert
    ids = [entry["id"] for entry in kb_data]
    documents = [entry["text"] for entry in kb_data]
    metadatas = [{"source": entry["source"]} for entry in kb_data]

    collection.add(ids=ids, documents=documents, metadatas=metadatas)
    return collection

def retrieve_context(collection: chromadb.Collection, query: str, top_k: int) -> list[dict]:
    """Queries Chroma for the top_k closest matches and structures the output."""
    results = collection.query(query_texts=[query], n_results=top_k)
    
    passages = []
    if results and results["documents"]:
        for text, meta in zip(results["documents"][0], results["metadatas"][0]):
            passages.append({"text": text, "source": meta["source"]})
    return passages

def build_prompt(question: str, passages: list[dict]) -> str:
    """Constructs a strictly grounded context prompt with structural guardrails."""
    context_block = "\n\n".join(
        f"[Source: {p['source']}]\n{p['text']}" for p in passages
    )

    return f"""You are a support assistant. Answer the question using ONLY the context passages below. Each passage is tagged with its source file.

Rules:
- If the context does not contain enough information to answer, respond exactly with: "I don't know." Do not guess or use outside knowledge.
- When you do answer, cite the source(s) you used inline, like (source: file.md).
- Keep the answer concise.

Context:
{context_block}

Question: {question}

Answer:"""

def execute_rag(collection: chromadb.Collection, client: genai.Client, question: str, top_k: int = 3):
    """Executes the complete Retrieve -> Augment -> Generate lifecycle loop."""
    passages = retrieve_context(collection, question, top_k=top_k)
    prompt = build_prompt(question, passages)
    
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt
    )
    
    return passages, response.text.strip()

def main():
    # Verify environment key validation before initializing client
    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        print("Error: Please set your GOOGLE_API_KEY environment variable.")
        return

    client = genai.Client(api_key=api_key)
    
    print("Indexing knowledge base into Chroma Vector Database...")
    collection = build_index()
    print("Indexing complete.\n")

    # Core evaluation queries
    target_questions = [
        "How long do I have to get a full refund?",
        "How do I reset my password?",
        "What is the company's stock price today?"
    ]

    saved_results = []

    print("=== Running Base Pipeline Queries (Top-3) ===")
    for q in target_questions:
        passages, answer = execute_rag(collection, client, q, top_k=3)
        saved_results.append({"question": q, "passages": passages, "answer": answer})
        
        print(f"Q: {q}")
        print("Retrieved Sources:")
        for p in passages:
            print(f"  - [{p['source']}] {p['text'][:70]}...")
        print(f"A: {answer}")
        print("-" * 60)

    # Stretch Challenge: Top-1 Context Window Verification
    stretch_q = "How long do I have to get a full refund?"
    stretch_passages, stretch_answer = execute_rag(collection, client, stretch_q, top_k=1)
    
    print("\n=== Running Stretch Challenge Query (Top-1) ===")
    print(f"Q: {stretch_q}")
    print(f"Retrieved Source: [{stretch_passages[0]['source']}] {stretch_passages[0]['text']}")
    print(f"A: {stretch_answer}\n")

    # Write execution records directly out to submission format
    with open("results.md", "w", encoding="utf-8") as f:
        f.write("# RAG Pipeline Execution Results\n\n")
        
        for item in saved_results:
            f.write(f"## Q: {item['question']}\n\n")
            f.write("**Retrieved Sources:**\n")
            for p in item["passages"]:
                f.write(f"- ({p['source']}) {p['text']}\n")
            f.write(f"\n**Generated Answer:**\n{item['answer']}\n\n---\n\n")
            
        f.write("## Stretch Challenge: Top-1 vs Top-3 Context Analysis\n\n")
        f.write(f"**Question:** {stretch_q}\n\n")
        f.write(f"**Top-1 Answer Result:** {stretch_answer}\n\n")
        f.write(
            "**Context Window Trade-off Evaluation:**\n"
            "Using a restricted top-1 retrieval limits context overhead, but risks ignoring critical data if "
            "the top vector match doesn't completely address the query. Conversely, setting top_k too high "
            "introduces low-relevance background noise that dilutes target answers, inflates API token costs, "
            "and risks distracting the model's contextual alignment during generation."
        )
    
    print("Execution outputs successfully compiled into results.md!")

if __name__ == "__main__":
    main()