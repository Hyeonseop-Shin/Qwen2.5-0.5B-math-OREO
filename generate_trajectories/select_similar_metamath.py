#!/usr/bin/env python3
"""
Select MetaMath samples most similar to GSM8K using TF-IDF + cosine similarity.
"""

import argparse
import json
import logging
import os
import re
from typing import List, Dict, Any, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    level=logging.INFO
)
logger = logging.getLogger(__name__)


def extract_numerical_answer(text: str) -> Optional[str]:
    """Extract numerical answer from text."""
    # Try \boxed first
    boxed_match = re.search(r'\\boxed\{([^}]+)\}', text)
    if boxed_match:
        content = boxed_match.group(1)
        # Extract number from boxed content
        num_match = re.search(r'-?\d+(?:,\d{3})*(?:\.\d+)?', content.replace(',', ''))
        if num_match:
            return num_match.group().replace(',', '')

    # Try "The answer is X" pattern
    answer_match = re.search(
        r'(?:the\s+)?(?:final\s+)?answer\s+is[:\s]+([^\n.]+)',
        text, re.IGNORECASE
    )
    if answer_match:
        num_match = re.search(r'-?\d+(?:,\d{3})*(?:\.\d+)?', answer_match.group(1).replace(',', ''))
        if num_match:
            return num_match.group().replace(',', '')

    # Fallback: last number in text
    numbers = re.findall(r'-?\d+(?:,\d{3})*(?:\.\d+)?', text)
    if numbers:
        return numbers[-1].replace(',', '')

    return None


def load_gsm8k() -> List[Dict[str, Any]]:
    """Load GSM8K training set."""
    from datasets import load_dataset

    logger.info("Loading GSM8K dataset...")
    dataset = load_dataset("openai/gsm8k", "main", split="train")

    problems = []
    for item in dataset:
        # Extract answer from GSM8K format (#### NUMBER)
        answer_match = re.search(r'####\s*(.+?)$', item["answer"])
        answer = answer_match.group(1).strip() if answer_match else ""

        problems.append({
            "question": item["question"],
            "answer": answer
        })

    logger.info(f"Loaded {len(problems)} GSM8K problems")
    return problems


def load_metamath() -> List[Dict[str, Any]]:
    """Load MetaMathQA dataset."""
    from datasets import load_dataset

    logger.info("Loading MetaMathQA dataset...")
    dataset = load_dataset("meta-math/MetaMathQA", split="train")

    problems = []
    for item in dataset:
        question = item.get("query", item.get("question", ""))
        response = item.get("response", "")

        if not question or not response:
            continue

        # Extract answer
        answer = extract_numerical_answer(response)
        if not answer:
            continue

        problems.append({
            "question": question,
            "answer": answer,
            "response": response  # Keep original response for reference
        })

    logger.info(f"Loaded {len(problems)} MetaMath problems (with valid answers)")
    return problems


def compute_similarity_scores(
    gsm8k_questions: List[str],
    metamath_questions: List[str],
    batch_size: int = 10000
) -> np.ndarray:
    """
    Compute similarity scores between MetaMath questions and GSM8K centroid.
    Uses TF-IDF vectorization and cosine similarity.
    """
    logger.info("Computing TF-IDF vectors...")

    # Combine all questions for fitting the vectorizer
    all_questions = gsm8k_questions + metamath_questions

    # Fit TF-IDF vectorizer
    vectorizer = TfidfVectorizer(
        max_features=10000,
        stop_words='english',
        ngram_range=(1, 2),
        min_df=2
    )

    # Fit on all questions
    vectorizer.fit(all_questions)

    # Transform GSM8K questions
    logger.info("Vectorizing GSM8K questions...")
    gsm8k_vectors = vectorizer.transform(gsm8k_questions)

    # Compute GSM8K centroid (average vector)
    gsm8k_centroid = np.asarray(gsm8k_vectors.mean(axis=0)).flatten()
    gsm8k_centroid = gsm8k_centroid.reshape(1, -1)

    # Transform MetaMath questions in batches and compute similarity
    logger.info("Computing similarity scores for MetaMath questions...")
    n_metamath = len(metamath_questions)
    similarity_scores = np.zeros(n_metamath)

    for start_idx in range(0, n_metamath, batch_size):
        end_idx = min(start_idx + batch_size, n_metamath)
        batch = metamath_questions[start_idx:end_idx]

        batch_vectors = vectorizer.transform(batch)
        batch_similarities = cosine_similarity(batch_vectors, gsm8k_centroid).flatten()
        similarity_scores[start_idx:end_idx] = batch_similarities

        if (start_idx + batch_size) % 50000 == 0 or end_idx == n_metamath:
            logger.info(f"  Processed {end_idx}/{n_metamath} MetaMath questions")

    return similarity_scores


def select_top_k(
    problems: List[Dict[str, Any]],
    similarity_scores: np.ndarray,
    k: int
) -> List[Dict[str, Any]]:
    """Select top-k most similar problems."""
    # Get indices of top-k highest similarity scores
    top_indices = np.argsort(similarity_scores)[-k:][::-1]

    selected = []
    for idx in top_indices:
        problem = problems[idx].copy()
        problem["similarity_score"] = float(similarity_scores[idx])
        # Remove response field (not needed for trajectory generation)
        problem.pop("response", None)
        selected.append(problem)

    return selected


def select_top_k_distinct(
    problems: List[Dict[str, Any]],
    similarity_scores: np.ndarray,
    k: int
) -> List[Dict[str, Any]]:
    """Select top-k most similar problems with distinct questions."""
    # Sort indices by similarity score (descending)
    sorted_indices = np.argsort(similarity_scores)[::-1]

    selected = []
    seen_questions = set()

    for idx in sorted_indices:
        question = problems[idx]["question"].strip()

        # Skip if we've seen this exact question
        if question in seen_questions:
            continue

        seen_questions.add(question)

        problem = problems[idx].copy()
        problem["similarity_score"] = float(similarity_scores[idx])
        # Remove response field (not needed for trajectory generation)
        problem.pop("response", None)
        selected.append(problem)

        if len(selected) >= k:
            break

    return selected


def main():
    parser = argparse.ArgumentParser(
        description="Select MetaMath samples most similar to GSM8K"
    )
    parser.add_argument(
        "--num_samples", "-n",
        type=int,
        default=10000,
        help="Number of samples to select (default: 10000)"
    )
    parser.add_argument(
        "--output_path", "-o",
        type=str,
        default=None,
        help="Output path for selected samples"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed"
    )
    args = parser.parse_args()

    # Set default output path
    if args.output_path is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        output_dir = os.path.join(script_dir, "offline_dataset", "metamath")
        os.makedirs(output_dir, exist_ok=True)
        args.output_path = os.path.join(output_dir, f"metamath_similar_{args.num_samples // 1000}k.jsonl")

    # Ensure output directory exists
    output_dir = os.path.dirname(args.output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    # Load datasets
    gsm8k_problems = load_gsm8k()
    metamath_problems = load_metamath()

    # Extract questions
    gsm8k_questions = [p["question"] for p in gsm8k_problems]
    metamath_questions = [p["question"] for p in metamath_problems]

    # Compute similarity scores
    similarity_scores = compute_similarity_scores(gsm8k_questions, metamath_questions)

    # Select top-k distinct questions
    logger.info(f"Selecting top {args.num_samples} most similar DISTINCT samples...")
    selected = select_top_k_distinct(metamath_problems, similarity_scores, args.num_samples)

    # Print statistics
    scores = [p["similarity_score"] for p in selected]
    logger.info(f"Similarity score statistics:")
    logger.info(f"  Min: {min(scores):.4f}")
    logger.info(f"  Max: {max(scores):.4f}")
    logger.info(f"  Mean: {np.mean(scores):.4f}")
    logger.info(f"  Median: {np.median(scores):.4f}")

    # Save selected samples
    logger.info(f"Saving to {args.output_path}...")
    with open(args.output_path, "w") as f:
        for problem in selected:
            # Save without similarity score for trajectory generation
            output = {
                "question": problem["question"],
                "answer": problem["answer"]
            }
            f.write(json.dumps(output) + "\n")

    # Also save with similarity scores for analysis
    analysis_path = args.output_path.replace(".jsonl", "_with_scores.jsonl")
    with open(analysis_path, "w") as f:
        for problem in selected:
            f.write(json.dumps(problem) + "\n")

    logger.info(f"Done! Selected {len(selected)} samples")
    logger.info(f"  Main output: {args.output_path}")
    logger.info(f"  With scores: {analysis_path}")


if __name__ == "__main__":
    main()
