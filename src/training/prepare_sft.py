from src.feature.chunking import chunk_transcript
from src.inference.rag import LLMSettings, FallonTwinRAG
from openai import OpenAI
from pathlib import Path
from src.collection.db import TranscriptRepository
import random, math, json

def generate_instruction(chunk_text: str, client: OpenAI, model: str) -> str | None:
    prompt = """Given this Tonight Show monologue excerpt, 
    write a short 1-sentence user prompt asking Jimmy Fallon to tell a joke or monologue about this topic. 
    Output ONLY the prompt, or 'SKIP' if it is just filler/banter."""
    output = client.chat.completions.create(
        model = model or LLMSettings.llm_model,
        messages= [
            {"role": "system", "content": prompt},
            {"role": "user", "content": chunk_text}
        ])
    
    text = (output.choices[0].message.content or "").strip()

    
    if not text or text.upper() == "SKIP":
        return None
    return text


def save_jsonl(items: list[dict], path: Path) -> None:
    with path.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

def build_sft_dataset(output_dir : Path = Path("data"), val_ratio: float = 0.1) -> None:
    repo = TranscriptRepository()
    try:
        settings = LLMSettings()
        client = OpenAI(base_url=settings.llm_base_url, api_key=settings.llm_api_key)
        extracted_ids = repo.get_extracted_video_ids()
        random.Random(42).shuffle(extracted_ids)
        idx = max(1, math.floor(len(extracted_ids) * val_ratio))
        val_ids = extracted_ids[:idx]
        train_ids = extracted_ids[idx:]
        def extract_chunks(index):
            video = repo.get_video_by_id(index)
            # List of TranscriptChunk
            chunks = chunk_transcript(doc = video, overlap_snippets= 0)
            final_list = []
            for chunk in chunks:
                user_prompt = generate_instruction(chunk.text, client, settings.llm_model)
                if user_prompt is None:
                    continue
                message = {
                    "youtube_video_id": index, 
                    "messages":[
                        {"role": "system", "content": "You are Jimmy Fallon hosting The Tonight Show monologue. Match his upbeat, conversational, punchy setup-and-punchline cadence."},
                        {"role": "user", "content": user_prompt},
                        {"role": "assistant", "content": chunk.text}
                    ]
                }
                final_list.append(message)
            return final_list
        train_list = []
        val_list = []
        for index in extracted_ids:
            if index in train_ids:
                train_list.extend(extract_chunks(index))
            else:
                val_list.extend(extract_chunks(index))
        
        output_dir.mkdir(parents=True, exist_ok=True)
        save_jsonl(train_list, output_dir/"sft_train_v2.jsonl")
        save_jsonl(val_list, output_dir/"sft_val_v2.jsonl")
        print("Successfully saved into the data folder")
    finally:
        repo.close()
    


if __name__ == "__main__":
    build_sft_dataset()




