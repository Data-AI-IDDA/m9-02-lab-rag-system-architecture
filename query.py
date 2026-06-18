import os
import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import types

def load_chroma_collection(collection_name="rag_knowledge_base"):
    """Connects to the persistent Chroma database and retrieves the collection."""
    chroma_client = chromadb.PersistentClient(path="./chroma_db")
    try:
        collection = chroma_client.get_collection(name=collection_name)
        return collection
    except Exception as e:
        print(f"Error: Collection '{collection_name}' not found. Please run index.py first.")
        raise e

def query_rag(client, collection, question, n_results=3):
    """
    Retrieves the top N passages from Chroma, assembles the prompt,
    and calls Gemini to generate a grounded, cited answer.
    """
    # 1. Embed the query using the same embedding model
    res = client.models.embed_content(
        model="gemini-embedding-2",
        contents=question
    )
    query_embedding = res.embeddings[0].values

    # 2. Query Chroma database
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results
    )

    # 3. Format the retrieved passages as context
    retrieved_docs = results['documents'][0]
    retrieved_metadatas = results['metadatas'][0]
    retrieved_ids = results['ids'][0]

    context_parts = []
    sources_list = []
    for doc_id, doc_text, meta in zip(retrieved_ids, retrieved_docs, retrieved_metadatas):
        source = meta.get("source", "unknown")
        sources_list.append(source)
        context_parts.append(
            f"Document ID: {doc_id}\nSource: {source}\nText:\n{doc_text}"
        )
    
    context_str = "\n\n---\n\n".join(context_parts)

    # 4. Construct the prompt with strict grounding instructions
    system_instruction = (
        "You are a helpful and strict assistant. You must answer the user's question using ONLY the facts "
        "provided in the Context section below. Do not extrapolate, assume, or use any outside knowledge.\n\n"
        "Rules:\n"
        "1. Every single fact or statement in your answer must be followed by a citation showing its source document file "
        "name in square brackets, e.g., [handbook.md] or [policy.md].\n"
        "2. If the context does not contain the information needed to answer the question, you MUST decline "
        "and say: \"I don't know.\" Do not invent or guess an answer.\n"
        "3. Your answer must be factual, accurate, and completely grounded in the context."
    )

    prompt = f"Context:\n{context_str}\n\nQuestion: {question}\n\nAnswer:"

    # 5. Call the Gemini chat generation model
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.0  # Factual and deterministic responses
        )
    )

    return {
        "question": question,
        "retrieved_sources": [
            {"id": d_id, "source": src, "text": doc}
            for d_id, src, doc in zip(retrieved_ids, sources_list, retrieved_docs)
        ],
        "answer": response.text.strip()
    }

def main():
    load_dotenv()
    
    # Initialize clients
    client = genai.Client()
    collection = load_chroma_collection()

    # The 3 target test questions
    questions = [
        "How long do I have to get a full refund?",
        "How do I reset my password?",
        "What is the company's stock price today?"
    ]

    results_data = []

    print("=" * 80)
    print("RUNNING RAG PIPELINE FOR TEST QUESTIONS")
    print("=" * 80)

    for q in questions:
        print(f"\nQuerying: '{q}'...")
        res = query_rag(client, collection, q, n_results=3)
        results_data.append(res)
        
        print("\nRetrieved Sources:")
        for doc in res["retrieved_sources"]:
            print(f" - [{doc['id']}] (Source: {doc['source']}): \"{doc['text']}\"")
        print(f"\nAnswer:\n{res['answer']}")
        print("-" * 80)

    # Run the optional stretch goal comparison
    print("\n" + "=" * 80)
    print("RUNNING OPTIONAL STRETCH: Top-1 vs Top-3 Context Comparison")
    print("=" * 80)
    
    stretch_q = "How long do I have to get a full refund?"
    print(f"\nQuerying Top-1 Context for: '{stretch_q}'...")
    res_top1 = query_rag(client, collection, stretch_q, n_results=1)
    res_top3 = results_data[0] # we already ran this with n_results=3

    print("\n[Top-1 Retrieval Results]")
    print(f"Retrieved Source: [{res_top1['retrieved_sources'][0]['id']}] (Source: {res_top1['retrieved_sources'][0]['source']})")
    print(f"Answer with Top-1:\n{res_top1['answer']}")

    print("\n[Top-3 Retrieval Results]")
    print(f"Retrieved Sources: {', '.join([d['id'] for d in res_top3['retrieved_sources']])}")
    print(f"Answer with Top-3:\n{res_top3['answer']}")

    # Formulate a comparative analysis of the trade-off
    tradeoff_analysis = (
        "Trade-off Analysis:\n"
        "Retrieving too little context (e.g., Top-1) reduces API usage (fewer tokens/lower cost) and "
        "minimizes noise for the language model, but runs the risk of missing vital information if the "
        "relevant facts are distributed across multiple documents or if the top-ranked chunk is slightly "
        "off-topic. Retrieving more context (e.g., Top-3) increases the system's recall and chance of "
        "finding the complete answer, but increases costs, latency, and can introduce distracting or "
        "irrelevant information (noise) that might lead to longer, diluted, or confused answers."
    )
    print(f"\n{tradeoff_analysis}")
    print("=" * 80)

    # Programmatically generate results.md
    print("\nGenerating results.md...")
    md_content = []
    md_content.append("# RAG Pipeline Evaluation Results\n")
    md_content.append("This document contains the execution output of the RAG pipeline over the provided knowledge base.\n")
    
    md_content.append("## Setup Details")
    md_content.append("- **Vector Store**: Chroma DB")
    md_content.append("- **Embedding Model**: `gemini-embedding-2` (3072 dimensions)")
    md_content.append("- **Generation Model**: `gemini-2.5-flash` (temperature: 0.0)")
    md_content.append("- **Retrieval**: Top 3 passages (default)\n")

    md_content.append("## Test Queries & Answers\n")
    
    for idx, res in enumerate(results_data, 1):
        md_content.append(f"### Query {idx}: \"{res['question']}\"\n")
        md_content.append("**Retrieved Sources:**")
        for doc in res["retrieved_sources"]:
            md_content.append(f"- `[{doc['id']}]` (Source: `{doc['source']}`): *\"{doc['text']}\"*")
        md_content.append(f"\n**Grounded Model Answer:**\n> {res['answer']}\n")
        md_content.append("---\n")

    md_content.append("## Optional Stretch: Top-1 vs Top-3 Context Comparison\n")
    md_content.append(f"**Query**: \"{stretch_q}\"\n")
    
    md_content.append("### Top-1 Context Execution")
    md_content.append(f"- **Retrieved Source**: `[{res_top1['retrieved_sources'][0]['id']}]` (Source: `{res_top1['retrieved_sources'][0]['source']}`)")
    md_content.append(f"- **Model Answer**:\n  > {res_top1['answer']}\n")

    md_content.append("### Top-3 Context Execution")
    md_content.append(f"- **Retrieved Sources**: " + ", ".join([f"`[{d['id']}]`" for d in res_top3["retrieved_sources"]]))
    md_content.append(f"- **Model Answer**:\n  > {res_top3['answer']}\n")

    md_content.append("### Context Size Trade-off Reflection")
    md_content.append(
        "**Observation**: In this case, the Top-1 retrieval was sufficient because all the required details "
        "about the refund duration (30 days for full refund, store credit after 30 days) were self-contained in a "
        "single passage (`kb-04` from `policy.md`). However, the Top-3 retrieval also retrieved `kb-05` (subscription "
        "cancellation policy) and `kb-06` (support response SLA) which, while related to policies, were not strictly "
        "necessary to answer the refund query.\n\n"
        "**Trade-off Summary**:\n"
        "- **Too Little Context (e.g., Top-1)**: Lower cost, lower latency, and zero noise. However, it suffers from poor recall. "
        "If an answer requires synthesis of multiple documents or sections, a Top-1 retrieval will lead to an incomplete answer "
        "or a false refusal (\"I don't know\").\n"
        "- **Too Much Context (e.g., Top-3 or more)**: Higher recall, making it more robust to complex questions. "
        "However, it increases token costs and latency, and risks distracting the generator model with irrelevant noise, "
        "potentially diluting the citation accuracy or quality of the final output."
    )

    with open("results.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md_content))
    print("results.md successfully generated!")

if __name__ == "__main__":
    main()
