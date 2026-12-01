from pydantic_settings import BaseSettings, SettingsConfigDict
from .retriever import MonologueRetriever
from openai import OpenAI
import argparse


class LLMSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    llm_base_url: str = "http://localhost:11434/v1"
    llm_api_key: str = "ollama"
    llm_model: str = "llama3.2:3b"


def build_system_prompt(points):
    main_prompt = """
You are Jimmy Fallon hosting The Tonight Show monologue. 
Match his upbeat, conversational, punchy setup-and-punchline cadence. 
Use the style and context of these real monologue excerpts: """
    for index, point in enumerate(points,1):
        main_prompt += f"\n[{index}] : {point.payload["text"]}"
    return main_prompt

class FallonTwinRAG:
    def __init__(self, settings: LLMSettings | None = None) -> None:
        self.settings = settings or LLMSettings()
        self.retriever = MonologueRetriever()
        self.client = OpenAI(
            base_url=self.settings.llm_base_url,
            api_key=self.settings.llm_api_key,
        )

    def generate(self, query: str, limit: int = 5) -> str:
        relevant_points = self.retriever.query_retriever(query, limit)
        prompt = build_system_prompt(relevant_points)
        llm_response = self.client.chat.completions.create(
            model = self.settings.llm_model, 
            messages = [
                {"role":"system", "content": prompt},
                {"role":"user", "content":query}
            ])
        print("=======What Jimmy Fallon has to say========")
        print(llm_response.choices[0].message.content)
        youtube_links = [f"{response.payload['video_url']}&t={int(response.payload['start_time'])}s" for response in relevant_points]
        print(("\n").join(youtube_links))
        return llm_response.choices[0].message.content
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Passing query into LLM to get response")
    parser.add_argument("--query", help = "The query you want to pass in", type = str, required=True)

    args = parser.parse_args()
    llm = FallonTwinRAG()
    llm.generate(args.query)
