# RAG Results

## Q: How long do I have to get a full refund?

**Retrieved sources:** policy.md

**Retrieved passages:**
- [policy.md] Our refund policy allows a full refund within 30 days of purchase, provided the item is unused and in its original packaging. After 30 days, only store credit is offered.
- [policy.md] To cancel your subscription, open Account Settings and choose End Plan. Cancellation takes effect at the end of the current billing period; no partial refunds are given for the remaining days.
- [policy.md] Premium plan members get priority support, with a guaranteed first response within four business hours. Standard members receive a response within two business days.

**Answer:** You have 30 days from the date of purchase to get a full refund [policy.md].

## Q: How do I reset my password?

**Retrieved sources:** handbook.md, it.md, policy.md

**Retrieved passages:**
- [it.md] Reset your password from the login screen by clicking 'Forgot password'. A reset link is emailed to your registered address and expires after one hour for security.
- [policy.md] Premium plan members get priority support, with a guaranteed first response within four business hours. Standard members receive a response within two business days.
- [handbook.md] To power up a device that won't turn on, hold the power button for ten seconds, then connect the charger and wait two minutes before trying again.

**Answer:** Reset your password from the login screen by clicking 'Forgot password'. A reset link is emailed to your registered address [it.md].

## Q: What is the company's stock price today?

**Retrieved sources:** facilities.md, policy.md

**Retrieved passages:**
- [policy.md] Premium plan members get priority support, with a guaranteed first response within four business hours. Standard members receive a response within two business days.
- [policy.md] Our refund policy allows a full refund within 30 days of purchase, provided the item is unused and in its original packaging. After 30 days, only store credit is offered.
- [facilities.md] The office kitchen is restocked every Monday and Thursday. Please label personal items in the fridge; unlabelled food is cleared out each Friday evening.

**Answer:** I don't know based on the provided knowledge base.

## Stretch: top-1 retrieval

**Q:** How do I reset my password?
**Retrieved (k=1):** [it.md] Reset your password from the login screen by clicking 'Forgot password'. A reset link is emailed to your registered address and expires after one hour for security.
**Answer:** You can reset your password from the login screen by clicking 'Forgot password' [it.md].

**Trade-off:** Too little context (k=1) risks missing the passage that actually answers the question, forcing an unjustified 'I don't know'. Too much context wastes tokens, dilutes the relevant signal with unrelated text, and can lead the model to cite the wrong source. k=3 is a sensible middle ground for this small KB.