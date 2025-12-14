import re
import json
from datasets import Dataset

# --- Format Definition ---
SYSTEM_PROMPT = """
Respond in the following format:
<reasoning>
...
</reasoning>
<answer>
...
</answer>
"""

# --- Helper Functions ---
def extract_xml_answer(text: str) -> str:
    """Extracts the final answer from within the <answer> tag."""
    answer = text.split("<answer>")[-1]
    answer = answer.split("</answer>")[0]
    return answer.strip()

# --- Dataset Preparation Helper ---
def get_formatted_dataset(path: str = "unsloth_dataset.jsonl") -> list[dict]:
    """Loads the unsloth dataset and converts it to the prompts/answer format required by GRPO."""
    with open(path, "r", encoding="utf-8") as f:
        data = [json.loads(line) for line in f]

    formatted_data = []
    for item in data:
        # 'instruction' is used as the user prompt, 'output' as the gold answer
        formatted_data.append({
            'prompt': [
                {'role': 'system', 'content': SYSTEM_PROMPT},
                {'role': 'user', 'content': item['instruction']} 
            ],
            'answer': item['output'] # Original file's output
        })
    return formatted_data


# --- Reward Functions ---

def correctness_reward_func(prompts, completions, answer, **kwargs) -> list[float]:
    """Grants a 2.0 reward if the model's extracted answer matches the gold standard answer."""
    responses = [completion[0]['content'] for completion in completions]
    extracted_responses = [extract_xml_answer(r) for r in responses]
    return [2.0 if r == a else 0.0 for r, a in zip(extracted_responses, answer)]

def int_reward_func(completions, **kwargs) -> list[float]:
    """Grants a 0.5 reward if the extracted answer is a pure digit (useful for numerical questions)."""
    responses = [completion[0]['content'] for completion in completions]
    extracted_responses = [extract_xml_answer(r) for r in responses]
    return [0.5 if r.isdigit() else 0.0 for r in extracted_responses]

def strict_format_reward_func(completions, **kwargs) -> list[float]:
    """Checks for an exact match of the strict format requirements (including newlines)."""
    # Strict format pattern
    pattern = r"^<reasoning>\n.*?\n</reasoning>\n\n<answer>\n.*?\n</answer>\n*$"
    responses = [completion[0]["content"] for completion in completions]
    matches = [re.match(pattern, r, re.DOTALL) for r in responses]
    return [0.5 if match else 0.0 for match in matches]

def soft_format_reward_func(completions, **kwargs) -> list[float]:
    """Checks if <reasoning> and <answer> tags are present (relaxed matching)."""
    pattern = r"<reasoning>.*?</reasoning>.*?<answer>.*?</answer>"
    responses = [completion[0]["content"] for completion in completions]
    matches = [re.search(pattern, r, re.DOTALL) for r in responses]
    return [0.5 if match else 0.0 for match in matches]

def count_xml(text) -> float:
    """Calculates a score based on the presence and correct formatting of XML tags."""
    count = 0.0
    # Check for opening and closing tags
    if text.count("<reasoning>") == 1: count += 0.1
    if text.count("</reasoning>") == 1: count += 0.1
    if text.count("<answer>") == 1: count += 0.1
    if text.count("</answer>") == 1: count += 0.1

    # Check for precise tag structure including newlines (encouraging clear format)
    if text.count("<reasoning>\n") == 1: count += 0.125
    if text.count("\n</reasoning>\n") == 1: count += 0.125
    if text.count("\n<answer>\n") == 1: count += 0.125
        # Penalize content after the closing answer tag
        count -= len(text.split("\n</answer>\n")[-1]) * 0.001
    return count

def xmlcount_reward_func(completions, **kwargs) -> list[float]:
    """Applies the count_xml function as a reward."""
    contents = [completion[0]["content"] for completion in completions]
    return [count_xml(c) for c in contents]