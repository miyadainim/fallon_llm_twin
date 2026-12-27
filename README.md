# Jimmy Fallon LLM Twin

An end-to-end **LLM Twin** modeling Jimmy Fallon's *Tonight Show* monologue persona, built on the **FTI (Feature, Training, Inference)** ML systems architecture.

It ingests YouTube monologue transcripts into MongoDB, streams updates via Change Data Capture (CDC) and RabbitMQ into a Qdrant vector store, fine-tunes `Qwen2.5-7B-Instruct` with 4-bit QLoRA, and serves grounded, timestamp-cited responses through a FastAPI microservice backed by `llama.cpp`.

---

## Architecture

```mermaid
flowchart LR
    YT["YouTube (@fallontonight)"] --> DISC["Discovery & Extractor<br/>(yt-dlp, transcript-api)"]
    DISC --> MONGO["MongoDB (rs0)<br/>raw_transcripts"]
    MONGO -- "Change Stream (CDC)" --> RMQ["RabbitMQ"]
    RMQ --> WORKER["Feature Worker<br/>(Clean, Chunk, Embed)"]
    WORKER --> QDRANT["Qdrant Vector DB"]

    MONGO --> SFT["SFT Prep & 4-bit QLoRA<br/>(Qwen2.5-7B-Instruct)"]
    SFT -- "GGUF LoRA Adapter" --> LLAMA["llama-server (llama.cpp)<br/>--lora-scaled 0.4"]

    USER["Client / Swagger UI"] --> API["FastAPI (/health, /generate)"]
    API --> QDRANT
    API --> LLAMA
```

---

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Collection & CDC** | Python 3.11+, `uv`, `yt-dlp`, `youtube-transcript-api`, MongoDB 8.0 (`rs0`), RabbitMQ 4.4 (`pika`) |
| **Feature Pipeline** | `sentence-transformers`, Qdrant, Pydantic |
| **Fine-Tuning** | PyTorch, Hugging Face (`transformers`, `peft`, `trl`, `bitsandbytes`, `datasets`), 4-bit NF4 QLoRA |
| **Inference & Serving** | FastAPI, Uvicorn, Pydantic Settings, `llama.cpp` (`llama-server`), OpenAI Python SDK |
| **Infrastructure** | Docker Compose (local stateful services), AWS EC2 (GPU training) |

---

## Repository Structure

```text
fallon-llm-twin/
├── docker-compose.yml          # MongoDB (rs0), RabbitMQ, Qdrant
├── pyproject.toml              # uv-managed dependencies (+ optional [train] extra)
└── src/
    ├── collection/             # Stage 1–3: Discovery, extraction, MongoDB repo, CDC publisher
    │   ├── schemas.py
    │   ├── db.py
    │   ├── discovery.py
    │   ├── extractor.py
    │   └── cdc.py
    ├── feature/                # Stage 4: Cleaning, chunking, embeddings, Qdrant worker
    │   ├── schemas.py
    │   ├── cleaning.py
    │   ├── chunking.py
    │   ├── vector_db.py
    │   └── worker.py
    ├── training/               # Stage 5: Synthetic SFT dataset prep & 4-bit QLoRA training
    │   ├── prepare_sft.py
    │   └── train_qlora.py
    └── inference/              # Stage 6: Qdrant retriever, RAG pipeline, FastAPI service
        ├── schemas.py
        ├── retriever.py
        ├── rag.py
        └── api.py
```

---

## QLoRA Fine-Tuning & Evaluation

### Training Configuration
- **Base Model:** `Qwen/Qwen2.5-7B-Instruct` (4-bit NF4 double quantization, `float16` compute)
- **LoRA Config:** `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, targeting all attention and MLP projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`)
- **Dataset:** 301 monologue instruction-response pairs generated via reverse-prompting, split **by video ID** (275 train / 26 validation) to prevent episode data leakage.

### Training Convergence (`checkpoint-70`)

| Checkpoint | Train Loss | Eval Loss | Eval Perplexity ($e^{\text{loss}}$) | Eval Token Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| Step 10 (early Epoch 1) | 2.750 | — | — | — |
| **Epoch 1 (Step 35)** | 2.106 | 2.078 | 7.99 | 56.9% |
| **Epoch 2 (Step 70)** | **1.855** | **2.018** | **7.52** | **57.8%** |

### Inference Ablation & Optimization (`llama-server` on `Qwen2.5-7B + QLoRA`)

Controlled A/B experiments were run to diagnose repetition loops and raw caption artifacts observed at full adapter strength (`scale=1.0`):

| Configuration | Latency | Key Finding |
| :--- | :---: | :--- |
| `LoRA scale=1.0`, `top-k=5`, default sampling | 24.8s | Authentic Fallon cadence, but raw `-Aww.` dashes, 3x repetition loop, and cut-off ending |
| `LoRA scale=1.0`, `top-k=3`, `freq_penalty=0.15` | 13.4s | Severe repetition collapse (`-Oh, my God.` ×8) — confirmed adapter overfitting at `scale=1.0` |
| **`LoRA scale=0.4`, `top-k=3`, `max_tokens=250`, tight prompt** | **8.6s** | **~65% latency reduction**; zero repetition loops, zero verbatim RAG copy-paste, clean first-person delivery |

---

## Quickstart

### 1. Install Dependencies & Start Local Services
```bash
uv sync
docker compose up -d
```

### 2. Configure Environment (`.env`)
```env
RABBITMQ_DEFAULT_USER=admin
RABBITMQ_DEFAULT_PASS=admin

MONGO_URI=mongodb://localhost:27017/?replicaSet=rs0
MONGO_DB_NAME=fallon_twin

LLM_BASE_URL=http://localhost:8080/v1
LLM_API_KEY=local
LLM_MODEL=fallon-twin
```

### 3. Run the Data & Feature Pipelines (Optional — if ingesting fresh videos)
```bash
uv run python -m src.collection.discovery
uv run python -m src.collection.extractor
uv run python -m src.collection.cdc
uv run python -m src.feature.worker
```

### 4. Serve the Fine-Tuned Model (`llama.cpp`)
Convert the PEFT LoRA checkpoint to GGUF (`convert_lora_to_gguf.py`), then launch `llama-server`:
```bash
llama-server \
  -hf Qwen/Qwen2.5-7B-Instruct-GGUF:Q4_K_M \
  --lora-scaled fallon-lora.gguf:0.4 \
  --alias fallon-twin \
  -c 4096 \
  --host 0.0.0.0 \
  --port 8080
```

### 5. Start the FastAPI Inference Service
```bash
uv run uvicorn src.inference.api:app --reload --port 8000
```

Visit **`http://localhost:8000/docs`** for interactive Swagger documentation, or query directly:

```bash
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"query": "What do you think about Trump and China?", "limit": 3}'
```

**Example Response (`200 OK`):**
```json
{
  "answer": "...",
  "sources": [
    {
      "title": "Trump Winces During Military Ceremony, Judge Restores White House Access to Banned Reporters",
      "timestamped_youtube_url": "https://www.youtube.com/watch?v=-qBKLfM2uiA&t=100s",
      "similarity_score": 0.5746
    }
  ],
  "model": "fallon-twin",
  "latency_ms": 8631.9
}
```

---

## Roadmap

- [x] **Phase 1 — Core Text Twin:** End-to-end MongoDB/CDC/RabbitMQ/Qdrant pipeline, 4-bit QLoRA fine-tuning, `llama.cpp` serving, FastAPI inference API, and latency/quality ablations.
- [ ] **Phase 1.5 — Frontend & v2 Fine-Tune:** Gradio UI, assistant-only loss masking, and caption-dash cleanup in SFT data.
- [ ] **Phase 2 — Zero-Shot TTS Voice Cloning:** Clean 10s monologue reference extraction (`Silero-VAD`) and low-latency voice cloning microservice.
- [ ] **Phase 3 — Lip-Sync Avatar:** Front-facing desk loop curation and async lip-sync generation with watermarked output.
