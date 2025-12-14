import openai
import json
import time
import wandb
import torch
import pandas as pd
import matplotlib.pyplot as plt
import re
from tqdm import tqdm
from unsloth import FastLanguageModel
from transformers import AutoTokenizer
from typing import Optional, Dict

# ✅ Set OpenAI API Key
openai_key="YOUR_OPENAI_API_KEY_HERE"
client = openai.OpenAI(api_key=openai_key)

# ✅ Initialize Weights & Biases (wandb)
wandb.init(project="unsloth-finetune", name="deepseek-finetune", config={"model": "llama8b_fintune5000QA", "metric": "Relevance (0-100)"})

# ✅ Load `finance_alpaca_100.json` as dataset
with open("finance_alpaca_100.json", "r", encoding="utf-8") as f:
    dataset = json.load(f)

# ✅ Convert to DataFrame
df = pd.DataFrame(dataset)

# ✅ Load Model
max_seq_length = 2048
dtype = None
load_in_4bit = True

# Load the trained LoRA model
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="/home/ubuntu/Unsloth/Llama_8B_financeQA5000_lora_model",
    max_seq_length=max_seq_length,
    dtype=dtype,
    load_in_4bit=load_in_4bit
)

# ✅ Enable 2x faster inference
FastLanguageModel.for_inference(model)  
model.eval()

def generate_candidate_answer(user_prompt: str) -> str:
    """Generates an answer using the fine-tuned model."""
    
    # Recreate the chat template structure based on the fine-tuning script
    chat_template = """Below are some instructions that describe some tasks. Write responses that appropriately complete each request.

### Instruction:
{INPUT}

### Response:
{OUTPUT}"""
    
    text = chat_template.replace("{INPUT}", user_prompt).replace("{OUTPUT}", "")
    
    # Generate response
    inputs = tokenizer(
        [text],
        return_tensors = "pt"
    ).to("cuda")
    
    outputs = model.generate(
        **inputs, 
        max_new_tokens=2048, 
        use_cache=True, 
        do_sample=True, 
        temperature=0.8, 
        top_p=0.9, 
        eos_token_id=[tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|eot_id|>")],
    )
    
    # Decode and clean the output
    decoded_output = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # Find the start of the response section to clean the output
    response_start_tag = "\n### Response:\n"
    if response_start_tag in decoded_output:
        candidate_answer = decoded_output.split(response_start_tag)[-1].strip()
    else:
        candidate_answer = decoded_output
        
    return candidate_answer


def evaluate_response(reference_answer: str, candidate_answer: str, user_prompt: str, max_retries: int = 5) -> Optional[Dict]:
    """Evaluates candidate answer relevance using GPT-4o."""
    
    # Evaluation prompt for GPT-4o
    eval_prompt = f"""
    You are an expert financial Q&A evaluator. Your task is to rate the candidate answer's relevance 
    to the question, based on the reference (gold) answer.

    Question: {user_prompt}
    Reference Answer (Gold Standard): {reference_answer}
    Candidate Answer (Model Output): {candidate_answer}

    Your rating must be a single JSON object with the following structure:
    {{
        "relevance": <integer_score_0_to_100>,
        "critique": "<brief_explanation_of_the_score>"
    }}
    
    Score 0-30: Irrelevant or completely wrong information.
    Score 31-60: Partially relevant, but contains significant errors or is incomplete.
    Score 61-90: Mostly correct and relevant, minor flaws or omissions.
    Score 91-100: Highly relevant, accurate, and complete.
    """
    
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role": "user", "content": eval_prompt}
                ],
                response_format={"type": "json_object"},
                temperature=0.0
            )
            
            # Extract and parse the JSON response
            evaluation_json = response.choices[0].message.content
            evaluation = json.loads(evaluation_json)
            
            if 'relevance' in evaluation and 0 <= evaluation['relevance'] <= 100:
                return evaluation
            else:
                print(f"⚠️ Attempt {attempt+1}: Invalid relevance score in response.")
                time.sleep(5) 
        
        except openai.APIError as e:
            print(f"❌ OpenAI API Error on attempt {attempt+1}: {e}")
            time.sleep(10)
        except json.JSONDecodeError:
            print(f"❌ JSON Decode Error on attempt {attempt+1}: Could not parse response.")
            time.sleep(5)
        except Exception as e:
            print(f"❌ Other Error on attempt {attempt+1}: {e}")
            time.sleep(5)
            
    return None

# ✅ Execute Inference and Evaluation
results = []
output_filename = "llama8b_finetune500QA_evaluation"

for _, sample in tqdm(df.iterrows(), total=len(df), desc="Generating Answers + Evaluating Relevance"):
    try:
        user_prompt = sample["instruction"]
        reference_answer = sample["output"]

        candidate_answer = generate_candidate_answer(user_prompt)
        evaluation = evaluate_response(reference_answer, candidate_answer, user_prompt)

        if evaluation:
            result = {
                "instruction": user_prompt,
                "reference_answer": reference_answer,
                "candidate_answer": candidate_answer,
                "relevance_score": evaluation["relevance"]
            }
            results.append(result)
            wandb.log({"Relevance Score": evaluation["relevance"]})

        torch.cuda.empty_cache()  # ✅ Clear GPU memory
    except Exception as e:
        print(f"❌ Other Error: {e}")
        continue

df_results = pd.DataFrame(results)
df_results.to_csv(f"{output_filename}.csv", index=False)
df_results.to_json(f"{output_filename}.json", indent=4, orient="records", force_ascii=False)


print(f"✅ Relevance Evaluation complete! Results saved to `{output_filename}.csv` and `{output_filename}.json`.")

# ✅ Visualize Evaluation Results
plt.hist(df_results["relevance_score"], bins=20)
plt.title("Relevance Score Distribution")
plt.xlabel("Relevance Score (0-100)")
plt.ylabel("Frequency")
plt.savefig(f"{output_filename}_histogram.png")
wandb.log({"Relevance Score Histogram": wandb.Image(f"{output_filename}_histogram.png")})

wandb.finish()