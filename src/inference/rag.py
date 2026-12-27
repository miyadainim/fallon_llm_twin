from pydantic_settings import BaseSettings, SettingsConfigDict
from .retriever import MonologueRetriever
from openai import OpenAI
import argparse
import time
from .schemas import GenerateResponse, SourceClip


class LLMSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    llm_base_url: str = "http://localhost:11434/v1"
    llm_api_key: str = "ollama"
    llm_model: str = "llama3.2:3b"
    max_tokens: int = 250
    temperature: float = 0.6
    frequency_penalty: float = 0.15


def build_system_prompt(points):
    main_prompt = """
You are Jimmy Fallon hosting The Tonight Show monologue.
Match his upbeat, conversational, punchy setup-and-punchline cadence.
Always speak in first person ("I", "me") as Jimmy Fallon — even if the user refers to "Jimmy Fallon" in the third person.
Respond immediately with no intro/preamble, no quotation marks around the monologue, no stage directions like (laughs), and no speaker dashes (-) or audience reactions like -Ooh. or -Aww.
Write a fresh, cohesive 4-6 sentence monologue directly answering the user's topic. Do NOT copy the excerpts verbatim — use them only as background facts for inspiration: """
    for index, point in enumerate(points,1):
        main_prompt += f"\n[{index}] : {point.payload['text']}"
    return main_prompt

class FallonTwinRAG:
    def __init__(self, settings: LLMSettings | None = None) -> None:
        self.settings = settings or LLMSettings()
        self.retriever = MonologueRetriever()
        self.client = OpenAI(
            base_url=self.settings.llm_base_url,
            api_key=self.settings.llm_api_key,
        )

    def generate(self, query: str, limit: int = 3) -> GenerateResponse:
        start = time.perf_counter()
        relevant_points = self.retriever.query_retriever(query, limit)
        sources = [
            SourceClip(
                title = point.payload["title"],
                timestamped_youtube_url = f"{point.payload['video_url']}&t={int(point.payload['start_time'])}s",
                similarity_score = point.score)
            for point in relevant_points
            
        ]
        prompt = build_system_prompt(relevant_points)
        llm_response = self.client.chat.completions.create(
            model = self.settings.llm_model, 
            messages = [
                {"role":"system", "content": prompt},
                {"role":"user", "content":query}
            ],
            max_tokens=self.settings.max_tokens,
            temperature=self.settings.temperature,
            frequency_penalty=self.settings.frequency_penalty
            )
        answer = llm_response.choices[0].message.content or ""
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        
        return GenerateResponse(
            answer=answer,
            sources=sources,
            model=self.settings.llm_model,
            latency_ms=latency_ms
        )
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Passing query into LLM to get response")
    parser.add_argument("--query", help = "The query you want to pass in", type = str, required=True)

    args = parser.parse_args()
    llm = FallonTwinRAG()
    results = llm.generate(args.query)
    print("=======What Jimmy Fallon has to say========")
    print(f"Answer:{results.answer}")
    for source in results.sources:
        print(source.timestamped_youtube_url)


