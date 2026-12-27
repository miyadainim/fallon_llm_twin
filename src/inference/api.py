from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException

from .rag import FallonTwinRAG
from .schemas import GenerateRequest, GenerateResponse


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.rag = FallonTwinRAG()
    yield
    app.state.rag.client.close()


app = FastAPI(title="Fallon LLM Twin API", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model": app.state.rag.settings.llm_model}


@app.post("/generate", response_model=GenerateResponse)
def generate(request: GenerateRequest) -> GenerateResponse:
    try:
        results = app.state.rag.generate(request.query, request.limit)
        return results
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Upstream inference error: {exc}",
        ) from exc
    
