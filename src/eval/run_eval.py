import argparse
import hashlib
import json
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from openai import OpenAI

from src.eval.metrics import score_response
from src.inference.rag import build_system_prompt
from src.inference.retriever import MonologueRetriever


@dataclass(frozen=True)
class EvalConfig:
    name: str
    model: str
    rag_enabled: bool


CONFIGS: dict[str, EvalConfig] = {
    "base_qwen": EvalConfig(name="base_qwen", model="qwen2.5:7b", rag_enabled=False),
    "fallon_ft": EvalConfig(name="fallon_ft", model="fallon-qwen", rag_enabled=False),
    "base_qwen_rag": EvalConfig(name="base_qwen_rag", model="qwen2.5:7b", rag_enabled=True),
    "fallon_ft_rag": EvalConfig(name="fallon_ft_rag", model="fallon-qwen", rag_enabled=True),
}


def load_prompts(path: Path) -> list[dict[str, Any]]:
    prompts: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                prompts.append(json.loads(line))
    return prompts


def get_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (subprocess.SubprocessError, FileNotFoundError):
        return "unknown"


def summarize(rows: list[dict[str, Any]]) -> dict[str, float | int]:
    ok = [r for r in rows if r["error"] is None]
    if not ok:
        return {"count": 0, "errors": len(rows)}

    n = len(ok)
    return {
        "count": n,
        "errors": len(rows) - n,
        "first_person_rate": round(sum(r["metrics"]["has_first_person"] for r in ok) / n, 3),
        "stage_direction_rate": round(sum(r["metrics"]["has_stage_direction"] for r in ok) / n, 3),
        "speaker_dash_rate": round(sum(r["metrics"]["has_speaker_dash"] for r in ok) / n, 3),
        "in_target_length_rate": round(sum(r["metrics"]["in_target_length"] for r in ok) / n, 3),
        "avg_sentences": round(sum(r["metrics"]["sentence_count"] for r in ok) / n, 2),
        "avg_words": round(sum(r["metrics"]["word_count"] for r in ok) / n, 1),
        "avg_retrieval_ms": round(sum(r["retrieval_ms"] for r in ok) / n, 1),
        "avg_generation_ms": round(sum(r["generation_ms"] for r in ok) / n, 1),
        "avg_total_ms": round(sum(r["total_ms"] for r in ok) / n, 1),
        "leakage_hits": sum(bool(r["leakage_hit"]) for r in ok),
    }


def run_config(
    config: EvalConfig,
    prompts: list[dict[str, Any]],
    *,
    client: OpenAI,
    retriever: MonologueRetriever | None,
    dataset_path: Path,
    output_dir: Path,
    limit: int,
    temperature: float,
    max_tokens: int,
    base_url: str,
) -> Path:
    base_prompt = build_system_prompt([])
    prompt_hash = hashlib.sha256(base_prompt.encode("utf-8")).hexdigest()[:12]
    results: list[dict[str, Any]] = []

    print(f"\n=== Running {config.name} (model={config.model}, rag={config.rag_enabled}) ===")
    for item in prompts:
        query = item["query"]
        source_video_id = item.get("source_video_id")
        t_start = time.perf_counter()

        retrieval_ms = 0.0
        chunks = []
        retrieved_sources = []
        leakage_hit = False
        error: str | None = None
        answer = ""
        generation_ms = 0.0

        try:
            if config.rag_enabled:
                assert retriever is not None
                r_start = time.perf_counter()
                chunks = retriever.query_retriever(query, limit=limit)
                retrieval_ms = round((time.perf_counter() - r_start) * 1000, 2)
                retrieved_sources = [
                    {
                        "title": c.title,
                        "video_url": c.video_url,
                        "start_time": c.start_time,
                        "score": round(c.score, 4),
                    }
                    for c in chunks
                ]
                if source_video_id:
                    leakage_hit = any(source_video_id in c.video_url for c in chunks)

            system_prompt = build_system_prompt(chunks)
            g_start = time.perf_counter()
            response = client.chat.completions.create(
                model=config.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": query},
                ],
                max_tokens=max_tokens,
                temperature=temperature,
                frequency_penalty=0.15,
            )
            generation_ms = round((time.perf_counter() - g_start) * 1000, 2)
            answer = (response.choices[0].message.content or "").strip()
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"

        total_ms = round((time.perf_counter() - t_start) * 1000, 2)
        metrics = score_response(answer) if error is None else {}
        results.append(
            {
                "id": item["id"],
                "category": item.get("category", "unknown"),
                "source_video_id": source_video_id,
                "query": query,
                "answer": answer,
                "sources": retrieved_sources,
                "leakage_hit": leakage_hit,
                "metrics": metrics,
                "retrieval_ms": retrieval_ms,
                "generation_ms": generation_ms,
                "total_ms": total_ms,
                "error": error,
            }
        )
        status = "ERR" if error else f"{metrics['sentence_count']}s {metrics['word_count']}w"
        leak_flag = " [LEAK]" if leakage_hit else ""
        print(f"  [{item['id']}] {status} | {total_ms:.0f}ms{leak_flag}")

    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": get_git_commit(),
        "config": {
            "name": config.name,
            "model": config.model,
            "rag_enabled": config.rag_enabled,
            "retrieval_limit": limit if config.rag_enabled else 0,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "base_url": base_url,
            "prompt_sha256": prompt_hash,
            "dataset_path": str(dataset_path),
            "num_prompts": len(prompts),
        },
        "summary": {
            "all": summarize(results),
            "unseen": summarize([r for r in results if r["category"] == "unseen"]),
            "held_out": summarize([r for r in results if r["category"] == "held_out"]),
        },
        "results": results,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = output_dir / f"{ts}_{config.name}.json"
    out_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved manifest -> {out_path}")
    return out_path


def print_comparison_table(saved_paths: list[Path]) -> None:
    print("\n=== 2x2 Ablation Summary (all prompts) ===")
    header = f"{'config':<15} {'1stP':>6} {'stage':>6} {'dash':>6} {'len4-6':>7} {'words':>6} {'ret_ms':>7} {'gen_ms':>7} {'leaks':>6}"
    print(header)
    print("-" * len(header))
    for path in saved_paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        name = data["config"]["name"]
        s = data["summary"]["all"]
        if s["count"] == 0:
            print(f"{name:<15} (all {s['errors']} requests failed)")
            continue
        print(
            f"{name:<15} "
            f"{s['first_person_rate']:>6.2f} "
            f"{s['stage_direction_rate']:>6.2f} "
            f"{s['speaker_dash_rate']:>6.2f} "
            f"{s['in_target_length_rate']:>7.2f} "
            f"{s['avg_words']:>6.1f} "
            f"{s['avg_retrieval_ms']:>7.1f} "
            f"{s['avg_generation_ms']:>7.1f} "
            f"{s['leakage_hits']:>6d}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run reproducible 2x2 eval ablation.")
    parser.add_argument(
        "--config",
        default="all",
        choices=["all", *CONFIGS.keys()],
        help="Which configuration to evaluate (default: all).",
    )
    parser.add_argument("--prompts", type=Path, default=Path("eval/eval_prompts.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("eval/results"))
    parser.add_argument("--base-url", default="http://localhost:11434/v1")
    parser.add_argument("--api-key", default="ollama")
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--max-tokens", type=int, default=250)
    parser.add_argument("--timeout", type=float, default=60.0)
    args = parser.parse_args()

    selected = list(CONFIGS.values()) if args.config == "all" else [CONFIGS[args.config]]
    prompts = load_prompts(args.prompts)
    client = OpenAI(base_url=args.base_url, api_key=args.api_key, timeout=args.timeout, max_retries=0)
    needs_rag = any(c.rag_enabled for c in selected)
    retriever = MonologueRetriever() if needs_rag else None

    saved_paths: list[Path] = []
    try:
        for cfg in selected:
            saved_paths.append(
                run_config(
                    cfg,
                    prompts,
                    client=client,
                    retriever=retriever,
                    dataset_path=args.prompts,
                    output_dir=args.output_dir,
                    limit=args.limit,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                    base_url=args.base_url,
                )
            )
    finally:
        if retriever is not None:
            retriever.close()
        client.close()

    print_comparison_table(saved_paths)


if __name__ == "__main__":
    main()
