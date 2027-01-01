# Jimmy Fallon LLM Twin

An end-to-end **LLM Twin** modeling Jimmy Fallon's *Tonight Show* monologue persona, built on the **FTI (Feature, Training, Inference)** ML systems architecture — hardened with automated tests, explicit failure handling, reproducible evaluations, lineage-tracked data updates, latency monitoring, CI, Docker, and a lightweight web UI.

> **Status: Work in Progress** — The serving, testing, evaluation, and CI infrastructure are complete and verified (**43 passing tests**). The v2 fine-tune eliminated caption-dash artifacts and repetition loops, but qualitative review showed it still sounds closer to a generic chatbot than Fallon's punchy *setup → punchline* cadence. See [Feedback & Next Iteration (v3)](#feedback--next-iteration-v3) below.

---

## Architecture

```mermaid
flowchart LR
    YT["YouTube (@fallontonight)"] --> DISC["Discovery & Extractor<br/>(yt-dlp, transcript-api)"]
    DISC --> MONGO["MongoDB (rs0)<br/>raw_transcripts"]
    MONGO -- "Change Stream (CDC)" --> RMQ["RabbitMQ"]
    RMQ --> WORKER["Feature Worker<br/>(Clean v2, Chunk, Embed, Lineage)"]
    WORKER --> QDRANT["Qdrant Vector DB"]

    MONGO --> SFT["SFT Prep & 4-bit QLoRA<br/>(Qwen2.5-7B-Instruct)"]
    SFT -- "GGUF LoRA Adapter" --> LLAMA["llama-server / Ollama"]

    USER["Web UI (/) / Swagger (/docs)"] --> API["FastAPI<br/>(/, /health, /generate, /feedback)"]
    API --> QDRANT
    API --> LLAMA
```

---

## Production Engineering Highlights

| Area | What Was Built |
| :--- | :--- |
| **Automated Testing** | **43 fast tests** (`uv run python -m pytest -v`) covering schemas, retriever, RAG orchestration, API routes, UI/feedback endpoints, cleaning, chunking, worker ack/retry/dead-letter & deduplication, eval metrics, and load-test percentiles — **zero GPU, Docker, or credentials required**. |
| **Failure Handling & Boundaries** | Dependency injection across `MonologueRetriever`, `FallonTwinRAG`, and FastAPI (`Depends(get_rag)`); typed domain exceptions (`RetrieverError`, `LLMTimeoutError`, `LLMServiceError`, `LLMResponseError`); explicit SDK timeouts (`max_retries=0`); clean HTTP contracts (`422` / `502` / `503` / `504`) with safe error details; malformed LLM response guards. |
| **Reliable Data Updates** | Deterministic caption-artifact cleaning (`CLEANING_VERSION = "v2"`, preserving hyphenated words like `two-factor`); non-mutating chunking; lineage metadata (`cleaning_version`, `embedding_model`, `indexed_at`); testable `process_message(...)` separating `"ack"`, `"dead_letter"`, and `"retry"`; idempotent `uuid5` Qdrant point IDs. |
| **Monitoring & Load Testing** | Split latency (`retrieval_ms`, `generation_ms`, total `latency_ms`), structured JSON logs for `/generate` and `/feedback`, and an async concurrency load tester (`src/eval/load_test.py`) measuring `p50`/`p95`, throughput (RPS), and error rate. |
| **CI, Docker & UI** | GitHub Actions workflow (`.github/workflows/ci.yml`), `Dockerfile` + `.dockerignore`, verified `.gitignore` (`*.pem`, `*.gguf`, `.env`, `models/`, `data/`), and a zero-dependency chatbot UI (`src/ui/index.html`) with live latency readout and thumbs-up/down feedback. |

---

## Repository Structure

```text
fallon-llm-twin/
├── .github/workflows/ci.yml    # Automated pytest CI on push & PR
├── Dockerfile                  # FastAPI inference container
├── .dockerignore
├── docker-compose.yml          # MongoDB (rs0), RabbitMQ, Qdrant
├── pyproject.toml              # uv-managed deps (+ [train] extra, [dev] group)
├── eval/
│   ├── eval_prompts.jsonl      # 15 fixed aligned prompts (10 unseen + 5 held-out)
│   └── results/                # Saved JSON experiment manifests (git-tracked)
├── tests/                      # 43 automated unit & API tests
└── src/
    ├── collection/             # Discovery, extraction, MongoDB repo, CDC publisher
    ├── feature/                # Cleaning (v2), chunking, embeddings, Qdrant worker
    ├── training/               # Synthetic SFT dataset prep & 4-bit QLoRA training
    ├── eval/                   # Deterministic metrics, 2x2 ablation runner, load test
    ├── inference/              # Exceptions, schemas, retriever, RAG pipeline, FastAPI
    └── ui/index.html           # Zero-dependency chatbot UI with latency & feedback
```

---

## Evaluation Journey & Findings

All runs are stored as JSON manifests in `eval/results/` recording model, adapter, LoRA scale, decoding settings, `prompt_sha256`, per-prompt outputs, deterministic checks, and split latencies.

### Stage 1 — Training Convergence (v1, `checkpoint-70`)
- Split **by YouTube video ID** (275 train / 26 validation across 3 held-out episodes: `-qBKLfM2uiA`, `zOQLrSi1peE`, `dku-9J0KxTM`) to prevent episode leakage.
- Base model: `Qwen/Qwen2.5-7B-Instruct` (4-bit NF4 QLoRA, `r=16`, `lora_alpha=32`, `lora_dropout=0.05`).

| Checkpoint | Train Loss | Eval Loss | Eval Perplexity | Eval Token Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| Epoch 1 (Step 35) | 2.106 | 2.078 | 7.99 | 56.9% |
| Epoch 2 (Step 70) | 1.855 | 2.018 | 7.52 | 57.8% |

### Stage 2 — Manual Serving A/B Tests (`llama-server`)
- At `LoRA scale=1.0`, outputs showed raw `-Aww.` dashes and repetition loops (even with `frequency_penalty=0.15`), indicating overfitting.
- Dialing `--lora-scaled` down to **`0.4`** with tighter prompting and `max_tokens=250` cut latency from **24.8s → 8.6s** on the test query.

### Stage 3 — Reproducible Benchmark & v2 Iteration (`eval/eval_prompts.jsonl`)
Built a fixed 15-prompt benchmark (**10 unseen everyday topics** + **5 held-out *Tonight Show* topics**) with aligned `"Jimmy, ..."` phrasing to avoid confounding topic with prompt phrasing.

| Run | Decoding | `1stP` | `stage` | `dash` | `len4-6` | `avg_sents` | `avg_gen_ms` | Loops? |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_qwen` | greedy (`0.0`) | `0.92` | `0.54` | **`0.00`** | **`0.39`** | **`7.0`** | 16.7s | None (2 timeouts) |
| `v1 (scale=1.0)` | greedy (`0.0`) | **`1.00`** | **`0.00`** | `1.00` | `0.00` | `37.3` | 21.4s | Severe (15/15) |
| `v1 (scale=0.4)` | greedy (`0.0`) | **`1.00`** | **`0.00`** | `0.40` *(0.20 / 0.80)* | `0.07` | `26.5` | 23.6s | Frequent |
| `v2 (scale=0.4)` | greedy (`0.0`) | **`1.00`** | **`0.00`** | **`0.00`** | `0.13` | `19.2` | 24.9s | Still looped |
| **`v2 (scale=0.4)`** | **sampled (`0.6`, `top_p=0.9`, `rep=1.15`)** | **`0.93`** | **`0.00`** | **`0.00`** | **`0.33`** *(0.60 held-out)* | **`7.6`** *(6.4 held-out)* | **16.3s** | **Zero (0/15)** |

**Key root-cause findings:**
1. **v1 training data was noisy:** Auditing `sft_train.jsonl` showed **62.9%** (`173/275`) of train targets and **84.6%** (`22/26`) of val targets contained raw speaker dashes (`-Ooh. -Aww.`). That explained why v1 at `scale=0.4` leaked dashes on **80%** of held-out *Tonight Show* prompts vs. **20%** of unseen topics.
2. **`cleaning_v2` + `completion_only_loss=True` eliminated dashes:** `sft_train_v2.jsonl` dropped dashes from `62.9% → 2.2%` (`sft_val_v2.jsonl`: `84.6% → 0.0%`), driving generated speaker dashes from **`1.00 → 0.40 → 0.00`**.
3. **Final repetition loops were a decoding issue:** Switching from greedy decoding (`temp=0.0`) to production-style sampling (`temp=0.6`, `top_p=0.9`, `repetition_penalty=1.15`) eliminated all loops and cut latency **35%** (`24.9s → 16.3s`).
4. **Benchmark caveats:** `base_qwen` was evaluated at `temp=0.0` while the final `v2` run used `temp=0.6, rep_penalty=1.15`, and deterministic checks measure *format compliance* rather than comedic quality.

---

## Feedback & Next Iteration (v3)

Qualitative review of the 15 `v2` sampled responses identified that the model **eliminated loops and caption artifacts**, but still sounds like a generic AI chatbot attempting comedy (long anecdotes, explanatory endings) rather than Fallon's punchy *setup → build-up → punchline* delivery.

Auditing `sft_train_v2.jsonl` confirmed this is a **training data granularity** problem — not a LoRA rank or epoch problem:
- **Word count:** median **141 words** (mean `134.9`, max `162`) — arbitrary 800-char slices glue multiple jokes/transitions together instead of single ~25–65 word jokes.
- **Starts mid-sentence (lowercase):** **19.3%** (`53/275`).
- **Ends without punctuation:** **26.2%** (`72/275`).
- **Guest/show-plug boilerplate:** **20.7%** (`57/275`).

**Planned improvements (v3):**
- [ ] Curate **single self-contained monologue jokes** (`setup → punchline`, ~25–65 words, zero guest plugs, zero mid-sentence cuts) while keeping Fallon's real wording verbatim.
- [ ] Add a weighted evaluation rubric alongside deterministic checks (**persona 30%**, **comedy/punchline 25%**, **relevance 15%**, **spoken delivery 15%**, **coherence 10%**, **conciseness 5%**), treating repetition & unfinished outputs as separate hard-fail flags.
- [ ] Re-evaluate `base_qwen` vs. `v2` vs. `v3` at identical sampling settings (`temp=0.6`, `top_p=0.9`, `repetition_penalty=1.15`) and with RAG enabled.
- [ ] Shrink the inference Docker image (~10 GB → ~1–1.5 GB) by installing **CPU-only PyTorch** in `Dockerfile` and adding `--no-cache`.

---

## Quickstart

### 1. Install Dependencies & Run Tests (No GPU / Docker Required)
```bash
uv sync --dev
uv run python -m pytest -v
```

### 2. Start Local Services & Configure `.env`
```bash
docker compose up -d
```

```env
RABBITMQ_DEFAULT_USER=admin
RABBITMQ_DEFAULT_PASS=admin

MONGO_URI=mongodb://localhost:27017/?replicaSet=rs0
MONGO_DB_NAME=fallon_twin

LLM_BASE_URL=http://localhost:11434/v1
LLM_API_KEY=ollama
LLM_MODEL=qwen2.5:7b
```

### 3. Run the FastAPI Service & Web UI
```bash
uv run uvicorn src.inference.api:app --reload --port 8000
```
- **Web UI:** `http://localhost:8000/` (chatbot, latency breakdown, thumbs-up/down feedback, WIP notes)
- **Swagger Docs:** `http://localhost:8000/docs`
- **Health Check:** `http://localhost:8000/health`

### 4. Run via Docker
```bash
docker build -t fallon-llm-twin-api .
docker run --rm -p 8000:8000 \
  -e QDRANT_HOST=host.docker.internal \
  -e LLM_BASE_URL=http://host.docker.internal:11434/v1 \
  -e LLM_MODEL=qwen2.5:7b \
  fallon-llm-twin-api
```

### 5. Reproducible Evaluation & Load Testing
```bash
# Run eval ablation
uv run python -m src.eval.run_eval --config all --temperature 0.0

# Run async concurrency load test (best against a GPU host)
uv run python -m src.eval.load_test --requests 10 --concurrency 2 --output eval/results/load_test.json
```
