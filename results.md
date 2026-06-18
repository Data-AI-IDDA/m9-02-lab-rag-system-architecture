# RAG Pipeline Results

## Standard Pipeline (Top-3 Context)

**Q: How long do I have to get a full refund?**
Retrieved Sources: policy.md, policy.md, policy.md
Answer: You have 30 days of purchase to get a full refund [policy.md].

---

**Q: How do I reset my password?**
Retrieved Sources: it.md, handbook.md, policy.md
Answer: To reset your password, go to the login screen and click 'Forgot password' [it.md]. A reset link will be sent to your registered email address and will expire after one hour for security [it.md].

---

**Q: What is the company's stock price today?**
Retrieved Sources: facilities.md, it.md, policy.md
Answer: I don't know.

---

## Stretch Goal: Top-1 Context

**Q: How long do I have to get a full refund?**
Retrieved Sources (Top-1): policy.md
Answer: You have 30 days of purchase to get a full refund [policy.md].

**Trade-off:** Using top-1 context returned the same answer here because the refund policy was clearly stated in a single passage; however, for complex questions that span multiple sources, top-1 risks incomplete answers, while top-3 provides broader coverage at the cost of potentially introducing irrelevant noise into the prompt.