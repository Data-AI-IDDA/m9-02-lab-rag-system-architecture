# RAG Pipeline Evaluation Results

This document contains the execution output of the RAG pipeline over the provided knowledge base.

## Setup Details
- **Vector Store**: Chroma DB
- **Embedding Model**: `gemini-embedding-2` (3072 dimensions)
- **Generation Model**: `gemini-2.5-flash` (temperature: 0.0)
- **Retrieval**: Top 3 passages (default)

## Test Queries & Answers

### Query 1: "How long do I have to get a full refund?"

**Retrieved Sources:**
- `[kb-04]` (Source: `policy.md`): *"Our refund policy allows a full refund within 30 days of purchase, provided the item is unused and in its original packaging. After 30 days, only store credit is offered."*
- `[kb-05]` (Source: `policy.md`): *"To cancel your subscription, open Account Settings and choose End Plan. Cancellation takes effect at the end of the current billing period; no partial refunds are given for the remaining days."*
- `[kb-06]` (Source: `policy.md`): *"Premium plan members get priority support, with a guaranteed first response within four business hours. Standard members receive a response within two business days."*

**Grounded Model Answer:**
> You have 30 days from the date of purchase to get a full refund [policy.md]. This is provided the item is unused and in its original packaging [policy.md].

---

### Query 2: "How do I reset my password?"

**Retrieved Sources:**
- `[kb-07]` (Source: `it.md`): *"Reset your password from the login screen by clicking 'Forgot password'. A reset link is emailed to your registered address and expires after one hour for security."*
- `[kb-02]` (Source: `handbook.md`): *"To power up a device that won't turn on, hold the power button for ten seconds, then connect the charger and wait two minutes before trying again."*
- `[kb-06]` (Source: `policy.md`): *"Premium plan members get priority support, with a guaranteed first response within four business hours. Standard members receive a response within two business days."*

**Grounded Model Answer:**
> Reset your password from the login screen by clicking 'Forgot password' [it.md]. A reset link is emailed to your registered address and expires after one hour for security [it.md].

---

### Query 3: "What is the company's stock price today?"

**Retrieved Sources:**
- `[kb-10]` (Source: `facilities.md`): *"The office kitchen is restocked every Monday and Thursday. Please label personal items in the fridge; unlabelled food is cleared out each Friday evening."*
- `[kb-01]` (Source: `handbook.md`): *"Employees may park in lot B after 6pm on weekdays. Lot A is reserved for visitors during business hours and requires a pass from reception."*
- `[kb-09]` (Source: `it.md`): *"Company laptops back up automatically to the cloud every night at 2am while connected to the office network. Files in the Desktop and Documents folders are included; external drives are not."*

**Grounded Model Answer:**
> I don't know.

---

## Optional Stretch: Top-1 vs Top-3 Context Comparison

**Query**: "How long do I have to get a full refund?"

### Top-1 Context Execution
- **Retrieved Source**: `[kb-04]` (Source: `policy.md`)
- **Model Answer**:
  > You have 30 days of purchase to get a full refund [policy.md].

### Top-3 Context Execution
- **Retrieved Sources**: `[kb-04]`, `[kb-05]`, `[kb-06]`
- **Model Answer**:
  > You have 30 days from the date of purchase to get a full refund [policy.md]. This is provided the item is unused and in its original packaging [policy.md].

### Context Size Trade-off Reflection
**Observation**: In this case, the Top-1 retrieval was sufficient because all the required details about the refund duration (30 days for full refund, store credit after 30 days) were self-contained in a single passage (`kb-04` from `policy.md`). However, the Top-3 retrieval also retrieved `kb-05` (subscription cancellation policy) and `kb-06` (support response SLA) which, while related to policies, were not strictly necessary to answer the refund query.

**Trade-off Summary**:
- **Too Little Context (e.g., Top-1)**: Lower cost, lower latency, and zero noise. However, it suffers from poor recall. If an answer requires synthesis of multiple documents or sections, a Top-1 retrieval will lead to an incomplete answer or a false refusal ("I don't know").
- **Too Much Context (e.g., Top-3 or more)**: Higher recall, making it more robust to complex questions. However, it increases token costs and latency, and risks distracting the generator model with irrelevant noise, potentially diluting the citation accuracy or quality of the final output.