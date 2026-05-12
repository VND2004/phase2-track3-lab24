# Lab 24 - Full Evaluation & Guardrail System

## Overview
This repo implements a complete evaluation and guardrail stack for a lightweight RAG pipeline over the provided company corpus. It includes synthetic testset generation, RAG-style quality metrics, failure clustering, pairwise and absolute LLM-as-Judge scaffolding, human calibration with Cohen's kappa, input/output guardrails, adversarial tests, latency benchmarking, and a production deployment blueprint. The default run is local and deterministic so the lab can be reproduced without spending API quota; setting `USE_LLM_RAG=1`, `USE_LLM_GUARD=1`, or `--use-llm` enables the configured NVIDIA-compatible endpoints.

## Setup
```bash
conda activate vin-lab
pip install -r requirements.txt
```

Environment variables are loaded from `.env` for optional NVIDIA endpoint usage.

## Results Summary

### Phase A (RAGAS-style Eval)
- Test set: 50 questions (25 simple, 13 reasoning, 12 multi-context)
- Faithfulness: 1.000 | AR: 0.443 | CP: 0.638 | CR: 0.680
- Eval mode: local overlap fallback | Estimated eval cost: $0.00
- Observation: answer relevancy is below 0.5, mostly because the fallback generator returns extractive context snippets rather than directly phrased answers.
- Failure clusters are documented in `phase-a/failure_analysis.md`.

### Phase B (LLM-Judge)
- Pairwise judge: 30 questions with swap-and-average columns in `phase-b/pairwise_results.csv`
- Absolute scoring: 4 dimensions with overall average in `phase-b/absolute_scores.csv`
- Cohen's kappa: 0.583 (moderate agreement, usable for monitoring)
- Bias report and chart: `phase-b/judge_bias_report.md`, `phase-b/bias_plot.png`

### Phase C (Guardrails)
- PII redaction: VN regex plus optional Presidio; test results in `phase-c/pii_test_results.csv`
- Adversarial defense: 20/20 blocked in `phase-c/adversarial_test_results.csv`
- Output guard: 10/10 unsafe detected and 10/10 safe allowed in `phase-c/output_guard_test_results.csv`
- Latency benchmark over 100 requests: L1 P95 0.64ms, L2 P95 1.10ms, L3 P95 0.22ms

### Phase D (Blueprint)
- Production SLOs, architecture diagram, alert playbook, and cost estimate are in `phase-d/blueprint.md`.

## How to Run
```bash
conda activate vin-lab
python -m scripts.run_testset
python -m scripts.run_ragas_eval
python -m scripts.run_failure_analysis
python -m scripts.run_judge
python phase-b/kappa_analysis.py
python -m scripts.run_bias_report
python -m scripts.run_guardrails --n 100
```

## Demo Video
Add the demo video or unlisted link under `demo/`.
