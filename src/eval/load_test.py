import argparse
import asyncio
import json
import math
import time
from collections import Counter
from pathlib import Path

import httpx


def percentile(values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile on a non-empty list of floats."""
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return round(ordered[lo], 2)
    frac = idx - lo
    return round(ordered[lo] + frac * (ordered[hi] - ordered[lo]), 2)


async def send_one(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    url: str,
    payload: dict,
) -> dict:
    async with sem:
        t0 = time.perf_counter()
        try:
            resp = await client.post(url, json=payload)
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
            record = {
                "status_code": resp.status_code,
                "elapsed_ms": elapsed_ms,
                "retrieval_ms": None,
                "generation_ms": None,
                "error": None,
            }
            if resp.status_code == 200:
                body = resp.json()
                record["retrieval_ms"] = body.get("retrieval_ms")
                record["generation_ms"] = body.get("generation_ms")
            else:
                record["error"] = resp.text[:200]
            return record
        except httpx.HTTPError as exc:
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
            return {
                "status_code": 0,
                "elapsed_ms": elapsed_ms,
                "retrieval_ms": None,
                "generation_ms": None,
                "error": f"{type(exc).__name__}: {exc}",
            }


async def run_load_test(
    url: str,
    query: str,
    limit: int,
    num_requests: int,
    concurrency: int,
    timeout: float,
) -> dict:
    payload = {"query": query, "limit": limit}
    sem = asyncio.Semaphore(concurrency)
    t_start = time.perf_counter()
    async with httpx.AsyncClient(timeout=timeout) as client:
        tasks = [send_one(client, sem, url, payload) for _ in range(num_requests)]
        results = await asyncio.gather(*tasks)
    wall_seconds = max(time.perf_counter() - t_start, 1e-9)

    ok = [r for r in results if r["status_code"] == 200]
    total_ms = [r["elapsed_ms"] for r in ok]
    retrieval_ms = [r["retrieval_ms"] for r in ok if r["retrieval_ms"] is not None]
    generation_ms = [r["generation_ms"] for r in ok if r["generation_ms"] is not None]
    status_counts = dict(Counter(str(r["status_code"]) for r in results))

    return {
        "url": url,
        "requests": num_requests,
        "concurrency": concurrency,
        "ok": len(ok),
        "errors": num_requests - len(ok),
        "error_rate": round((num_requests - len(ok)) / num_requests, 4) if num_requests else 0.0,
        "wall_seconds": round(wall_seconds, 2),
        "throughput_rps": round(num_requests / wall_seconds, 3),
        "latency_ms": {"p50": percentile(total_ms, 50), "p95": percentile(total_ms, 95)},
        "retrieval_ms": {"p50": percentile(retrieval_ms, 50), "p95": percentile(retrieval_ms, 95)},
        "generation_ms": {"p50": percentile(generation_ms, 50), "p95": percentile(generation_ms, 95)},
        "status_counts": status_counts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Lightweight async load test for /generate.")
    parser.add_argument("--url", default="http://localhost:8000/generate")
    parser.add_argument("--query", default="Jimmy, tell us why people drink iced coffee in winter.")
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--requests", type=int, default=10)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    report = asyncio.run(
        run_load_test(
            url=args.url,
            query=args.query,
            limit=args.limit,
            num_requests=args.requests,
            concurrency=args.concurrency,
            timeout=args.timeout,
        )
    )
    print(json.dumps(report, indent=2))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved report -> {args.output}")


if __name__ == "__main__":
    main()
