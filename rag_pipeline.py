import json
import os
import chromadb
import google.generativeai as genai

# Configure Gemini API from environment variable
api_key = os.getenv("GOOGLE_API_KEY")
if not api_key:
    raise ValueError("GOOGLE_API_KEY not found! Please set the environment variable.")

genai.configure(api_key=api_key)

# Initialize ChromaDB in-memory client
chroma_client = chromadb.Client()
collection = chroma_client.create_collection(name="knowledge_base_collection")

def index_knowledge_base(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    documents = []
    metadatas = []
    ids = []
    
    for idx, item in enumerate(data):
        documents.append(item["text"])
        metadatas.append({"source": item["source"]})
        ids.append(f"doc_{idx}")
        
    collection.add(
        documents=documents,
        metadatas=metadatas,
        ids=ids
    )
    print(f"Successfully indexed {len(documents)} passages.")

# NOTE ON CHUNKING: 
# If these were full-length documents instead of pre-structured JSON objects, 
# we would need to split them into smaller chunks. Large documents capture too much 
# broad semantics, which dilutes embedding precision, and they can easily exceed 
# the LLM's context window limits or inject irrelevant noise into the prompt.

def retrieve_and_build_prompt(question, n_results=3):
    results = collection.query(
        query_texts=[question],
        n_results=n_results
    )
    
    retrieved_docs = results['documents'][0]
    retrieved_metadata = results['metadatas'][0]
    
    prompt = (
        "You are a helpful assistant. Answer the question using ONLY the provided context below.\n"
        "If the answer cannot be found in the context, strictly reply with 'I don't know'.\n"
        "Do not invent or extrapolate any information.\n"
        "For every factual claim you make, explicitly cite its source at the end of the sentence using [Source Name] format.\n\n"
        "CONTEXT:\n"
    )
    
    sources_used = []
    for doc, meta in zip(retrieved_docs, retrieved_metadata):
        source_name = meta['source']
        prompt += f"- [Source: {source_name}] {doc}\n"
        sources_used.append(source_name)
        
    prompt += f"\nQUESTION: {question}\nANSWER:"
    
    return prompt, sources_used

def generate_answer(prompt):
    model = genai.GenerativeModel("gemini-2.5-flash")
    response = model.generate_content(prompt)
    return response.text

if __name__ == "__main__":
    # Indexing step
    index_knowledge_base("knowledge_base.json")
    
    # Required test queries
    questions = [
        "How long do I have to get a full refund?",
        "How do I reset my password?",
        "What is the company's stock price today?"
    ]
    
    print("\n--- Standard Pipeline Execution (Top-3 Context) ---")
    for q in questions:
        print("\n" + "="*60)
        print(f"QUERY: {q}")
        
        prompt, sources = retrieve_and_build_prompt(q, n_results=3)
        print(f"RETRIEVED SOURCES: {sources}")
        
        answer = generate_answer(prompt)
        print(f"FINAL ANSWER:\n{answer}")

    # Optional Stretch Goal: Testing Top-1 Context trade-off
    print("\n\n--- Stretch Goal: Testing Top-1 Context ---")
    stretch_query = "How long do I have to get a full refund?"
    print(f"QUERY: {stretch_query}")
    
    prompt_top1, sources_top1 = retrieve_and_build_prompt(stretch_query, n_results=1)
    print(f"RETRIEVED SOURCES (Top-1): {sources_top1}")
    
    answer_top1 = generate_answer(prompt_top1)
    print(f"FINAL ANSWER (Top-1):\n{answer_top1}")