# RAG Pipeline Execution Results

## Q How long do I have to get a full refund

Retrieved Sources
- (policy.md) Our refund policy allows a full refund within 30 days of purchase, provided the item is unused and in its original packaging. After 30 days, only store credit is offered.
- (policy.md) To cancel your subscription, open Account Settings and choose End Plan. Cancellation takes effect at the end of the current billing period; no partial refunds are given for the remaining days.
- (handbook.md) Annual leave must be requested at least two weeks in advance through the HR portal. Unused leave does not roll over past the end of the calendar year.

Generated Answer
You have within 30 days of purchase to get a full refund, provided the item is unused and in its original packaging (source policy.md).

---

## Q How do I reset my password

Retrieved Sources
- (it.md) Reset your password from the login screen by clicking 'Forgot password'. A reset link is emailed to your registered address and expires after one hour for security.
- (it.md) The error code 0x80070005 means 'access denied'. Run the application as administrator, or ask IT to grant your account write permission to the target folder.
- (handbook.md) To power up a device that won't turn on, hold the power button for ten seconds, then connect the charger and wait two minutes before trying again.

Generated Answer
You can reset your password from the login screen by clicking 'Forgot password' (source it.md).

---

## Q What is the company's stock price today

Retrieved Sources
- (policy.md) Premium plan members get priority support, with a guaranteed first response within four business hours. Standard members receive a response within two business days.
- (facilities.md) The office kitchen is restocked every Monday and Thursday. Please label personal items in the fridge; unlabelled food is cleared out each Friday evening.
- (handbook.md) Employees may park in lot B after 6pm on weekdays. Lot A is reserved for visitors during business hours and requires a pass from reception.

Generated Answer
I don't know.

---

## Stretch Challenge Top-1 vs Top-3 Context Analysis

Question How long do I have to get a full refund

Top-1 Answer Result You have within 30 days of purchase to get a full refund, provided the item is unused and in its original packaging (source policy.md).

Context Window Trade-off Evaluation
Using a restricted top-1 retrieval limits context overhead, but risks ignoring critical data if the top vector match doesn't completely address the query. Conversely, setting top_k too high introduces low-relevance background noise that dilutes target answers, inflates API token costs, and risks distracting the model's contextual alignment during generation.