from pydantic_settings import BaseSettings
from datasets import load_dataset
from transformers import BitsAndBytesConfig
from peft import LoraConfig, prepare_model_for_kbit_training
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer


class TrainingConfig(BaseSettings):
    base_model: str = "Qwen/Qwen2.5-7B-Instruct"
    train_file: str = "data/sft_train_v2.jsonl"
    val_file: str = "data/sft_val_v2.jsonl"
    output_dir: str = "models/fallon-qlora-v2"
    num_train_epochs: int = 3
    learning_rate: float = 2e-4
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 4

# This helps to shrink the frozen weights in the base model
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

# This helps to split the change in weights into the two matrices using the rank
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)


if __name__ == "__main__":
    config = TrainingConfig()

    dataset = load_dataset(
        "json",
        data_files = {"train":config.train_file, 
                     "validation":config.val_file})
    #Convert messages -> prompt/completion
    def to_prompt_completion(example):
        msgs = example["messages"]
        return {
            "prompt": msgs[:-1],       # system + user (masked to -100)
            "completion": msgs[-1:],   # assistant monologue ONLY (trained!)
        }

    dataset = dataset.map(to_prompt_completion, remove_columns=dataset["train"].column_names)

    #Extracting Model from HuggingFace
    model = AutoModelForCausalLM.from_pretrained(
        config.base_model,
        quantization_config=bnb_config,
        dtype=torch.float16,
        device_map="auto",
    )
    model = prepare_model_for_kbit_training(model)

    # Tokenizer to change inputs
    tokenizer = AutoTokenizer.from_pretrained(config.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token


    sft_config = SFTConfig(
        output_dir=config.output_dir,
        num_train_epochs=config.num_train_epochs,
        learning_rate=config.learning_rate,
        per_device_train_batch_size = config.per_device_train_batch_size,
        gradient_accumulation_steps= config.gradient_accumulation_steps,
        fp16=False,
        bf16=False,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=10,
        max_length=1024,
        completion_only_loss=True,

    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        processing_class=tokenizer,  # trl >= 0.12 uses processing_class (was tokenizer)
        peft_config=lora_config,
    )
    trainer.train()
    trainer.model.save_pretrained(config.output_dir)
    tokenizer.save_pretrained(config.output_dir)



