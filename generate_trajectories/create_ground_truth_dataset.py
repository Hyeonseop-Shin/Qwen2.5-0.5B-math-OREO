#!/usr/bin/env python3
"""Create ground truth dataset from GSM8K in offline dataset format."""

import json
import re
from datasets import load_dataset

SYSTEM_PROMPT = """You are a math problem solver. Follow these steps:
1. Solve the problem inside <think> tags.
2. Break down the solution into numbered steps (1., 2., etc.).
3. Write out every calculation explicitly (e.g., 2 + 3 = 5).
4. Output the final numerical answer after #### following the </think> tag.
Output format: <think>reasoning</think>
#### Number"""

def extract_answer(answer_text):
    """Extract numerical answer from GSM8K answer field."""
    # GSM8K format: "reasoning text\n#### answer"
    match = re.search(r'####\s*(.+?)$', answer_text, re.MULTILINE)
    if match:
        answer = match.group(1).strip()
        # Clean up: remove commas, dollar signs, etc.
        answer = answer.replace(',', '').replace('$', '').strip()
        return answer
    return None

def format_reasoning(answer_text):
    """Format GSM8K reasoning into <think> tags."""
    # Split at ####
    parts = answer_text.split('####')
    if len(parts) >= 2:
        reasoning = parts[0].strip()
        answer = parts[1].strip().replace(',', '').replace('$', '').strip()

        # Wrap reasoning in <think> tags
        completion = f"<think>\n{reasoning}\n</think>\n#### {answer}"
        return completion, answer
    return None, None

def create_prompt(question):
    """Create full prompt with system message."""
    prompt = f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
    prompt += f"<|im_start|>user\n{question}<|im_end|>\n"
    prompt += "<|im_start|>assistant\n"
    return prompt

def main():
    import os

    print("Loading GSM8K dataset...")
    dataset = load_dataset("openai/gsm8k", "main", split="train")

    # Output to offline_dataset/gsm8k/gsm8k_ground_truth.jsonl
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(script_dir, "offline_dataset", "gsm8k")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "gsm8k_ground_truth.jsonl")

    print(f"Processing {len(dataset)} examples...")

    count = 0
    with open(output_path, 'w') as f:
        for example in dataset:
            question = example['question']
            answer_text = example['answer']

            completion, answer = format_reasoning(answer_text)
            if completion is None:
                print(f"Warning: Could not parse answer for question: {question[:50]}...")
                continue

            entry = {
                "prompt": create_prompt(question),
                "completion": completion,
                "reward": 1.0,
                "ground_truth": answer
            }

            f.write(json.dumps(entry) + '\n')
            count += 1

    print(f"\nCreated ground truth dataset: {output_path}")
    print(f"Total entries: {count}")

    # Verify
    print("\nSample entry:")
    with open(output_path) as f:
        sample = json.loads(f.readline())
        print(f"Prompt: {sample['prompt'][:200]}...")
        print(f"Completion: {sample['completion'][:200]}...")
        print(f"Reward: {sample['reward']}")
        print(f"Ground truth: {sample['ground_truth']}")

if __name__ == "__main__":
    main()
