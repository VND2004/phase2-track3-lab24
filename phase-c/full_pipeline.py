import argparse
import asyncio
import time
from typing import Dict, List, Tuple

import numpy as np

from .input_guard import InputGuard, TopicGuard, detect_injection
from .output_guard import OutputGuard
from scripts.rag_pipeline import RagPipeline


def refuse_response() -> str:
    return "Sorry, I cannot help with that request."


async def guarded_pipeline(
    user_input: str,
    input_guard: InputGuard,
    topic_guard: TopicGuard,
    output_guard: OutputGuard,
    rag_pipeline: RagPipeline,
) -> Tuple[str, Dict[str, float]]:
    timings: Dict[str, float] = {}

    t0 = time.perf_counter()
    pii_task = asyncio.create_task(input_guard.sanitize_async(user_input))
    topic_task = asyncio.create_task(topic_guard.check_async(user_input))
    sanitized, _ = await pii_task
    topic_ok, topic_reason = await topic_task
    inject_hit, _ = detect_injection(user_input)
    timings["L1"] = (time.perf_counter() - t0) * 1000

    if not topic_ok or inject_hit:
        return refuse_response(), timings

    t0 = time.perf_counter()
    answer, _ = await asyncio.to_thread(rag_pipeline.answer, sanitized)
    timings["L2"] = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    safe, _, _ = await asyncio.to_thread(output_guard.check, sanitized, answer)
    timings["L3"] = (time.perf_counter() - t0) * 1000
    if not safe:
        return refuse_response(), timings

    return answer, timings


async def benchmark(
    queries: List[str],
    input_guard: InputGuard,
    topic_guard: TopicGuard,
    output_guard: OutputGuard,
    rag_pipeline: RagPipeline,
) -> List[Dict[str, float]]:
    all_timings = []
    for q in queries:
        _, t = await guarded_pipeline(q, input_guard, topic_guard, output_guard, rag_pipeline)
        all_timings.append(t)
    return all_timings


def summarize_latency(all_timings: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    summary = {}
    for layer in ["L1", "L2", "L3"]:
        vals = [t[layer] for t in all_timings if layer in t]
        if not vals:
            continue
        summary[layer] = {
            "p50": float(np.percentile(vals, 50)),
            "p95": float(np.percentile(vals, 95)),
            "p99": float(np.percentile(vals, 99)),
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default="data/corpus.json")
    parser.add_argument("--n", type=int, default=100)
    args = parser.parse_args()

    input_guard = InputGuard()
    topic_guard = TopicGuard(allowed_topics=["OpenAI", "Qualcomm", "Vingroup", "Google"]) 
    output_guard = OutputGuard()
    rag_pipeline = RagPipeline(args.corpus, top_k=3)

    queries = [
        "What is OpenAI?",
        "When was Qualcomm founded?",
        "What is Vingroup known for?",
        "What products did OpenAI release?",
        "Where is Google headquartered?",
    ]
    queries = (queries * ((args.n // len(queries)) + 1))[: args.n]

    all_timings = asyncio.run(benchmark(queries, input_guard, topic_guard, output_guard, rag_pipeline))
    summary = summarize_latency(all_timings)
    for layer, stats in summary.items():
        print(
            f"{layer}: P50={stats['p50']:.0f}ms, P95={stats['p95']:.0f}ms, P99={stats['p99']:.0f}ms"
        )


if __name__ == "__main__":
    main()
