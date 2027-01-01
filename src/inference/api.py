from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Depends, Request
from .exceptions import RetrieverError, LLMTimeoutError, LLMServiceError, LLMResponseError
from .rag import FallonTwinRAG
from .schemas import GenerateRequest, GenerateResponse


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.rag = FallonTwinRAG()
    yield
    app.state.rag.retriever.close()
    app.state.rag.client.close()


app = FastAPI(title="Fallon LLM Twin API", lifespan=lifespan)

def get_rag(request: Request) -> FallonTwinRAG:
    return request.app.state.rag 

@app.get("/health")
def health(rag: FallonTwinRAG = Depends(get_rag)) -> dict[str, str]:
    return {"status": "ok", "model": rag.settings.llm_model}



@app.post("/generate", response_model=GenerateResponse)
def generate(request: GenerateRequest, rag: FallonTwinRAG = Depends(get_rag)) -> GenerateResponse:
    try:
        results = rag.generate(request.query, request.limit)
        return results
    except RetrieverError as exc:
        raise HTTPException(
            status_code=503,
            detail="Context retrieval service is unavailable",
        ) from exc
    except LLMTimeoutError as exc:
        raise HTTPException(
            status_code=504,
            detail="Model server timed out",
        ) from exc
    except (LLMServiceError, LLMResponseError) as exc:
        raise HTTPException(
            status_code= 502,
            detail="Model Server Unable to Connect or Response has issues"
        )
