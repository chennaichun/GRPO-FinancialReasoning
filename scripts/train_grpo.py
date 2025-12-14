import wandb
import torch
import pandas as pd
from unsloth import FastLanguageModel
from trl import GRPOConfig, GRPOTrainer
from reward_utils import (
    xmlcount_reward_func, 
    soft_format_reward_func, 
    strict_format_reward_func, 
    int_reward_func, 
    correctness_reward_func,
    get_formatted_dataset
)
from vllm import SamplingParams

# --- Configuration ---
use_full_dataset = True # Set to True for full dataset training; False for 100 sample training

# 1. Initialize Weights & Biases
project_name = "GRPO_Llama3.1_8B_Finance"
run_name = "full_dataset" if use_full_dataset else "100_samples"

wandb.init(
    project=project_name, 
    name=f"finetune_grpo_Llama-3.1-8B_{run_name}", 
    job_type="training", 
    anonymous="allow"
)

# 2. Model Loading and LoRA Setup
max_seq_length = 1024
lora_rank = 32 if use_full_dataset else 16 
gpu_util = 0.85 # Adjust based on GPU resources

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="meta-llama/meta-Llama-3.1-8B-Instruct",
    max_seq_length=max_seq_length,
    load_in_4bit=True,
    fast_inference=True,
    max_lora_rank=lora_rank,
    gpu_memory_utilization=gpu_util,
)

model = FastLanguageModel.get_peft_model(
    model,
    r=lora_rank,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    lora_alpha=lora_rank,
    use_gradient_checkpointing="unsloth",
    random_state=3407,
)

# 3. Dataset Preparation
dataset = get_formatted_dataset(path="unsloth_dataset.jsonl")

if not use_full_dataset:
    # Use only the first 100 samples
    dataset = dataset[:100]
    print(f"Using {len(dataset)} samples for training (100 sample mode)")
else:
    print(f"Using {len(dataset)} samples for training (Full dataset mode)")

max_prompt_length = 256

# 4. GRPO Training Arguments Configuration
training_args = GRPOConfig(
    learning_rate=5e-6,
    optim="paged_adamw_8bit",
    warmup_ratio=0.1,
    lr_scheduler_type="cosine",
    logging_steps=10000 if use_full_dataset else 1,
    
    # Batch and Generation Settings
    per_device_train_batch_size=4 if use_full_dataset else 1,
    gradient_accumulation_steps=2 if use_full_dataset else 1,
    num_generations=2 if use_full_dataset else 4, 
    
    # Length Settings
    max_prompt_length=max_prompt_length,
    max_completion_length=max_seq_length - max_prompt_length,
    
    # Epochs and Steps
    num_train_epochs=1 if use_full_dataset else -1,
    max_steps= -1 if use_full_dataset else 250, # Limit steps for 100 samples
    
    save_steps=250,
    max_grad_norm=0.1,
    report_to="none",
    output_dir="outputs",
)

# 5. Trainer Initialization and Launch
trainer = GRPOTrainer(
    model=model,
    processing_class=tokenizer,
    reward_funcs=[
        xmlcount_reward_func,
        soft_format_reward_func,
        strict_format_reward_func,
        int_reward_func,
        correctness_reward_func,
    ],
    args=training_args,
    train_dataset=dataset,
)
trainer.train()

# 6. Inference Example and Saving
text = tokenizer.apply_chat_template([
    {"role": "user", "content": "Calculate pi."},
], tokenize=False, add_generation_prompt=True)

sampling_params = SamplingParams(
    temperature=0.8,
    top_p=0.95,
    max_tokens=512,
)

output = model.fast_generate(
    [text],
    sampling_params=sampling_params,
    lora_request=None,
)[0].outputs[0].text

print(output)

model.save_lora(f"grpo_Llama3.1B(8B)_financeQA_{run_name}")
wandb.finish()