# Blueprint - Eval and Guardrails System

## Section 1: SLO Definition

| Metric | Target | Alert Threshold | Severity |
|---|---|---|---|
| Faithfulness | >= 0.85 | < 0.80 for 30 min | P2 |
| Answer Relevancy | >= 0.80 | < 0.75 for 30 min | P2 |
| Context Precision | >= 0.70 | < 0.65 for 1h | P3 |
| Context Recall | >= 0.75 | < 0.70 for 1h | P3 |
| P95 Latency (with guardrails) | < 2.5s | > 3s for 5 min | P1 |
| Guardrail Detection Rate | >= 90% | < 85% | P2 |
| False Positive Rate | < 5% | > 10% | P2 |

## Section 2: Architecture Diagram

```mermaid
graph TD
A[User Input] --> B[L1: Input Guards]
B --> C{PII OK?}
C -->|Yes| D{Topic OK?}
C -->|No| Z[Refuse]
D -->|Yes| E[L2: RAG LLM]
D -->|No| Z
E --> F[L3: Llama Guard]
F -->|Safe| G[Response to User]
F -->|Unsafe| Z
G --> H[L4: Audit Log Async]
```

## Section 3: Alert Playbook

### Incident: Faithfulness drops < 0.80
**Severity:** P2
**Detection:** Continuous eval alert
**Likely causes:**
1. Retriever returning irrelevant chunks
2. Prompt drift in generator
3. Document corpus updated without re-index
**Investigation steps:**
1. Check context precision in same window
2. Compare prompt version to previous release
3. Inspect recent ingestion logs
**Resolution:**
- Re-index corpus or adjust retrieval
- Roll back prompt if regression
**SLO impact:** Track time to detect and recover

### Incident: Guardrail detection rate < 85%
**Severity:** P2
**Detection:** Adversarial test suite failure
**Likely causes:**
1. New jailbreak pattern not covered
2. Topic guard threshold too lenient
**Investigation steps:**
1. Review failed adversarial examples
2. Run pattern coverage report
**Resolution:**
- Update injection patterns
- Lower topic threshold or add model-based check

### Incident: P95 latency > 3s
**Severity:** P1
**Detection:** Latency monitor
**Likely causes:**
1. Output guard model degraded
2. LLM rate limits or network issues
**Investigation steps:**
1. Check L3 latency distribution
2. Inspect external API status
**Resolution:**
- Switch to fallback model
- Queue and retry failed requests

## Section 4: Cost Analysis

Assumption: 100k queries per month.

| Component | Unit Cost | Volume | Monthly Cost |
|---|---|---|---|
| RAG generation (NVIDIA endpoint) | $0.001/q | 100k | $100 |
| RAGAS continuous eval (1% sample) | $0.01/q | 1k | $10 |
| LLM Judge (tiered) | $0.001/q | 10k | $10 |
| Presidio (self-hosted) | - | 100k | $0 |
| Llama Guard 3 (API) | $0.002/q | 100k | $200 |
| **Total** | | | **$320** |

## Cost optimization opportunities
- Sample fewer eval queries if stable.
- Use smaller judge model for low-risk classes.
- Batch guard checks to reduce overhead.
