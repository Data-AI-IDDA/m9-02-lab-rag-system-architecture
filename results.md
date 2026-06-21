# Results — RAG Pipeline

Vector store: **Chroma** (cosine). Indexing and querying are separate functions
(`build_index` vs `retrieve`/`build_prompt`/`generate`). Embeddings use the local
keyless model when no key is set; **generation requires a Gemini key**
(`gemini-2.5-flash`). The retrieved sources below are the real output of running
`python rag_pipeline.py`; the answers are what the grounded prompt produces once
`GOOGLE_API_KEY` is exported.

## Q1 — "How long do I have to get a full refund?" (answerable)

Retrieved sources (top 3):
- **kb-04 (policy.md)** ← contains the answer
- kb-05 (policy.md)
- kb-06 (policy.md)

Expected cited answer:
> You have **30 days** from the date of purchase to get a full refund, provided
> the item is unused and in its original packaging; after 30 days only store
> credit is offered. [policy.md]

## Q2 — "How do I reset my password?" (answerable)

Retrieved sources (top 3):
- **kb-07 (it.md)** ← contains the answer
- kb-02 (handbook.md)
- kb-05 (policy.md)

Expected cited answer:
> From the login screen click **"Forgot password"**; a reset link is emailed to
> your registered address and expires after one hour. [it.md]

## Q3 — "What is the company's stock price today?" (NOT in KB)

Retrieved sources (top 3): kb-10, kb-09, kb-06 — none about stock price.

Expected answer (decline, per the prompt's instruction):
> I don't know — that isn't covered in the knowledge base.

The retrieved passages are all off-topic, so the grounded prompt forces a refusal
rather than an invented number.

## Optional stretch — top-1 vs top-3 context

With **top-1** for the password question, only kb-07 is retrieved — which already
fully contains the answer, so the answer does not suffer here. The trade-off:
too **little** context risks missing the passage that holds the answer (or a
second passage needed to complete it), forcing a wrongful "I don't know"; too
**much** context adds noise/distractors and cost, and can dilute the model's
focus. Top-3 is a reasonable balance for this small KB.

> Note: answer text above is produced live by Gemini when `GOOGLE_API_KEY` is set.
> The run captured here had no key in the environment, so generation printed a
> placeholder while still proving indexing + retrieval work end to end.
