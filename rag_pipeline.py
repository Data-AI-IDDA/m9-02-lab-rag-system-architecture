"""
Lab | Build the RAG Pipeline
============================

Full retrieve -> augment -> generate loop over `knowledge_base.json`:

  * INDEX  passages into a Chroma collection (with `source` as metadata).
  * QUERY  retrieve the top-3 passages and assemble a grounded prompt that
           must answer ONLY from context and say "I don't know" otherwise.
  * GENERATE  send the prompt to Gemini and return a CITED answer.

Embeddings: Gemini `gemini-embedding-001` if GOOGLE_API_KEY is set, else a
local keyless `sentence-transformers` model (so indexing/retrieval run with
no key). Generation always needs a Gemini key.

Run:  export GOOGLE_API_KEY=...   &&   python rag_pipeline.py
"""

import json
import os
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions

KB_PATH = Path(__file__).with_name("knowledge_base.json")
GEN_MODEL = "gemini-2.5-flash"


# --------------------------------------------------------------------------- #
# Embedding function for Chroma (keyless local by default).
# --------------------------------------------------------------------------- #
def make_embedding_function():
    api_key = os.environ.get("GOOGLE_API_KEY")
    if api_key:
        # Gemini embeddings via Chroma's Google adapter.
        return embedding_functions.GoogleGenerativeAiEmbeddingFunction(
            api_key=api_key, model_name="models/gemini-embedding-001"
        )
    # Keyless local fallback so the corpus can still be indexed/searched.
    return embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )


# --------------------------------------------------------------------------- #
# INDEX  (kept clearly separate from querying)
# --------------------------------------------------------------------------- #
def build_index():
    kb = json.loads(KB_PATH.read_text())
    client = chromadb.Client()  # in-memory; use PersistentClient to keep on disk
    # Fresh collection each run.
    try:
        client.delete_collection("knowledge_base")
    except Exception:
        pass
    collection = client.create_collection(
        name="knowledge_base",
        embedding_function=make_embedding_function(),
        metadata={"hnsw:space": "cosine"},
    )

    # NOTE on chunking: each KB entry is already a small, self-contained chunk,
    # so no splitting is needed today. If these were FULL documents we'd have to
    # chunk them first -- an embedding is a single fixed-size vector, so a whole
    # document would blur many topics into one point and retrieval would lose
    # precision (and could overflow the model's context). Splitting into focused
    # passages keeps each vector about one idea and keeps prompts small.
    collection.add(
        ids=[e["id"] for e in kb],
        documents=[e["text"] for e in kb],
        metadatas=[{"source": e["source"]} for e in kb],
    )
    return collection


# --------------------------------------------------------------------------- #
# QUERY  -> retrieve top-k and assemble a grounded, cited prompt.
# --------------------------------------------------------------------------- #
def retrieve(collection, question, k=3):
    res = collection.query(query_texts=[question], n_results=k)
    passages = []
    for doc, meta, _id in zip(
        res["documents"][0], res["metadatas"][0], res["ids"][0]
    ):
        passages.append({"id": _id, "source": meta["source"], "text": doc})
    return passages


def build_prompt(question, passages):
    context_block = "\n".join(
        f"[{p['source']}] {p['text']}" for p in passages
    )
    return f"""You are a support assistant. Answer the QUESTION using ONLY the
CONTEXT below. If the context does not contain the answer, reply exactly:
"I don't know — that isn't covered in the knowledge base."
Cite the source (the bracketed filename) for every fact you use.

CONTEXT:
{context_block}

QUESTION: {question}

ANSWER (with citations):"""


# --------------------------------------------------------------------------- #
# GENERATE
# --------------------------------------------------------------------------- #
def generate(prompt):
    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        return "[GOOGLE_API_KEY not set — generation skipped; see retrieved sources above]"
    from google import genai

    client = genai.Client(api_key=api_key)
    resp = client.models.generate_content(model=GEN_MODEL, contents=prompt)
    return resp.text.strip()


def answer_question(collection, question, k=3):
    passages = retrieve(collection, question, k=k)
    prompt = build_prompt(question, passages)
    answer = generate(prompt)
    return passages, answer


def main():
    collection = build_index()

    questions = [
        "How long do I have to get a full refund?",       # answerable -> kb-04
        "How do I reset my password?",                    # answerable -> kb-07
        "What is the company's stock price today?",       # NOT in KB -> decline
    ]

    for q in questions:
        passages, answer = answer_question(collection, q)
        print("=" * 78)
        print(f"QUESTION: {q}")
        print("Retrieved sources:")
        for p in passages:
            print(f"  - {p['id']} ({p['source']}): {p['text'][:70]}...")
        print(f"\nANSWER:\n{answer}\n")

    # Optional stretch: same answerable question with only top-1 context.
    print("#" * 78)
    print("STRETCH — top-1 only for 'How do I reset my password?'")
    passages, answer = answer_question(collection, "How do I reset my password?", k=1)
    print(f"Retrieved: {[p['id'] for p in passages]}")
    print(f"ANSWER:\n{answer}")


if __name__ == "__main__":
    main()
