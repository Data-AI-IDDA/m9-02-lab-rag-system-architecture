import json
import os
from pathlib import Path

import chromadb
from google import genai
from google.genai import types

ROOT = Path(__file__).parent
KB_PATH = ROOT / "knowledge_base.json"
RESULTS_PATH = ROOT / "results.md"

EMBED_MODEL = "gemini-embedding-001"
CHAT_MODEL = "gemini-2.5-flash"
TOP_K = 3

SYSTEM_INSTRUCTION = (
    "You answer strictly from the provided CONTEXT passages. "
    "If the context does not contain the answer, reply exactly: "
    '"I don\'t know based on the provided knowledge base." '
    "When you do answer, cite the source filename for each fact in brackets, "
    "e.g. [policy.md]. Do not invent facts or sources."
)

client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])


def embed(texts, task_type):
    resp = client.models.embed_content(
        model=EMBED_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(task_type=task_type),
    )
    return [e.values for e in resp.embeddings]


def build_index():
    # Each KB entry is already a coherent chunk. With full documents you'd
    # chunk to keep passages short enough to embed meaningfully and to fit
    # several relevant pieces into the model's context window.
    kb = json.loads(KB_PATH.read_text())

    chroma = chromadb.EphemeralClient()
    collection = chroma.get_or_create_collection("knowledge_base")

    ids = [item["id"] for item in kb]
    docs = [item["text"] for item in kb]
    metas = [{"source": item["source"]} for item in kb]
    vectors = embed(docs, "RETRIEVAL_DOCUMENT")

    collection.add(ids=ids, documents=docs, metadatas=metas, embeddings=vectors)
    return collection


def retrieve(collection, question, k=TOP_K):
    qvec = embed([question], "RETRIEVAL_QUERY")[0]
    res = collection.query(query_embeddings=[qvec], n_results=k)
    return list(zip(res["documents"][0], res["metadatas"][0]))


def answer(collection, question, k=TOP_K):
    hits = retrieve(collection, question, k=k)
    context = "\n".join(f"[{m['source']}] {doc}" for doc, m in hits)
    prompt = (
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION: {question}\n\n"
        "Answer using only the context above. Cite the source in brackets."
    )
    resp = client.models.generate_content(
        model=CHAT_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0,
        ),
    )
    return hits, resp.text.strip()


def main():
    collection = build_index()

    questions = [
        "How long do I have to get a full refund?",
        "How do I reset my password?",
        "What is the company's stock price today?",
    ]

    sections = ["# RAG Results\n"]
    for q in questions:
        hits, reply = answer(collection, q)
        sources = ", ".join(sorted({m["source"] for _, m in hits}))
        sections.append(f"## Q: {q}\n")
        sections.append(f"**Retrieved sources:** {sources}\n")
        sections.append("**Retrieved passages:**")
        for doc, meta in hits:
            sections.append(f"- [{meta['source']}] {doc}")
        sections.append(f"\n**Answer:** {reply}\n")

    # Stretch: top-1 retrieval on an answerable question
    q1 = "How do I reset my password?"
    hits1, reply1 = answer(collection, q1, k=1)
    sections.append("## Stretch: top-1 retrieval\n")
    sections.append(f"**Q:** {q1}")
    sections.append(f"**Retrieved (k=1):** [{hits1[0][1]['source']}] {hits1[0][0]}")
    sections.append(f"**Answer:** {reply1}\n")
    sections.append(
        "**Trade-off:** Too little context (k=1) risks missing the passage that "
        "actually answers the question, forcing an unjustified 'I don't know'. "
        "Too much context wastes tokens, dilutes the relevant signal with "
        "unrelated text, and can lead the model to cite the wrong source. "
        "k=3 is a sensible middle ground for this small KB."
    )

    output = "\n".join(sections)
    RESULTS_PATH.write_text(output)
    print(output)


if __name__ == "__main__":
    main()
