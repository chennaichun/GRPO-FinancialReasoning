
import wandb
from unsloth import FastLanguageModel
from datasets import load_dataset
from unsloth import to_sharegpt, standardize_sharegpt, apply_chat_template
from trl import SFTTrainer
from transformers import TrainingArguments
from unsloth import is_bfloat16_supported
import torch

# 1. Initialize Weights & Biases
wb_token = 'your token'
wandb.login(key=wb_token)
run = wandb.init(
    project='finetune_deepseep1.5b_5000QA', 
    job_type="training", 
    anonymous="allow"
)

# 2. Model Loading and LoRA Setup
max_seq_length = 2048
lora_rank = 16

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/DeepSeek-R1-Distill-Qwen-1.5B-unsloth-bnb-4bit",
    max_seq_length = max_seq_length,
    load_in_4bit = True,
)

model = FastLanguageModel.get_peft_model(
    model,
    r = lora_rank,
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj",],
    lora_alpha = lora_rank,
    use_gradient_checkpointing = "unsloth",
    random_state = 3407,
)

# 3. Dataset Preparation
dataset = load_dataset("gbharti/finance-alpaca", split="train")
dataset = dataset.select(range(100, 5100)) # Select 5000 samples

# Convert to ShareGPT format
dataset = to_sharegpt(
    dataset,
    merged_prompt="{instruction}[[\nYour input is:\n{input}]]",
    output_column_name="output",
    conversation_extension=3,
)
dataset = standardize_sharegpt(dataset)

# Apply Chat Template
chat_template = """Below are some instructions that describe some tasks. Write responses that appropriately complete each request.

### Instruction:
{INPUT}

### Response:
{OUTPUT}"""

dataset = apply_chat_template(
    dataset,
    tokenizer=tokenizer,
    chat_template=chat_template,
)

# 4. SFT Training
trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    train_dataset = dataset,
    dataset_text_field = "text",
    max_seq_length = max_seq_length,
    packing = False,
    args = TrainingArguments(
        per_device_train_batch_size = 2,
        gradient_accumulation_steps = 4,
        warmup_steps = 5,
        num_train_epochs = 3,
        learning_rate = 2e-4,
        fp16 = not is_bfloat16_supported(),
        bf16 = is_bfloat16_supported(),
        logging_steps = 1,
        optim = "adamw_8bit",
        weight_decay = 0.01,
        lr_scheduler_type = "linear",
        seed = 3407,
        output_dir = "outputs",
        report_to = "wandb", 
    ),
)

trainer.train()

# 5. Save Model
model.save_pretrained("deepseep1.5b_financeQA5000_lora_model")
tokenizer.save_pretrained("deepseep1.5b_financeQA5000_lora_model")
wandb.finish()