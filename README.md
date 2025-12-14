# Offline RL for Mathematical Reasoning

Improving mathematical reasoning in Qwen2.5-0.5B using offline reinforcement learning methods.

## Overview

This project implements offline RL methods to enhance multi-step mathematical reasoning in language models. The training pipeline follows:

**SFT → Trajectory Generation → Offline RL (OREO/ILQL)**

Target benchmark: [GSM8K](https://github.com/openai/grade-school-math) (grade school math word problems)

## Model

The trained model is available on Hugging Face:

**[golfoscar/qwen2.5-0.5b-math-oreo](https://huggingface.co/golfoscar/qwen2.5-0.5b-math-oreo)**

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("golfoscar/qwen2.5-0.5b-math-oreo")
tokenizer = AutoTokenizer.from_pretrained("golfoscar/qwen2.5-0.5b-math-oreo")
```

## Features

- **SFT Training**: Supervised fine-tuning with optional knowledge distillation
- **Trajectory Generation**: Multi-GPU parallel generation for offline RL datasets
- **OREO**: Offline REasoning Optimization with soft Bellman equation
- **ILQL**: Implicit Language Q-Learning with expectile regression
- **Multi-GPU Support**: Distributed training on 8x GPUs
- **GSM8K Evaluation**: Multi-process parallel evaluation

## Requirements

### Hardware
- 8x NVIDIA A5000 (24GB) or equivalent GPUs

### Software
```
Python 3.9
PyTorch 1.12.1
CUDA 12.2
NVIDIA Driver 535.171.04
transformers 4.45.0
accelerate 0.26.0
datasets
tqdm
```

### Environment Setup
```bash
conda create -n allganize python=3.9
conda activate allganize
pip install torch==1.12.1
pip install transformers==4.45.0 accelerate==0.26.0 datasets tqdm
```

## Quick Start

### 1. SFT Training
```bash
# Full pipeline (data prep + train + eval)
./sft/run_sft.sh

# Custom hyperparameters
LEARNING_RATE=1e-5 EPOCHS=3 OUTPUT_DIR=./checkpoints/sft ./sft/run_sft.sh
```

### 2. Trajectory Generation
```bash
cd generate_trajectories

# Generate trajectories (8 GPUs, 4 processes per GPU)
NUM_GPUS=8 PROCS_PER_GPU=4 NUM_TRAJECTORIES=8 TEMPERATURE=0.8 ./launch_generate.sh
```

### 3. OREO Training
```bash
NUM_GPUS=8 \
CHECKPOINT=./checkpoints/sft/best \
OFFLINE_DATA_PATH=./generate_trajectories/offline_dataset/gsm8k/gsm8k_temp08_topp095_traj8.jsonl \
OUTPUT_DIR=./checkpoints/oreo \
./algorithms/OREO/launch_train.sh
```

### 4. Evaluation
```bash
python evaluate/evaluate_multigpu.py --checkpoint ./checkpoints/oreo/best --num-gpus 8
```

## Project Structure

```
.
├── sft/                          # Supervised fine-tuning
│   ├── sft.py                    # Main training script
│   ├── run_sft.sh                # Pipeline launcher
│   └── data_preparation/         # Dataset processing
├── generate_trajectories/        # Trajectory generation
│   ├── generate_trajectories.py  # Multi-process generation
│   ├── launch_generate.sh        # Launch script
│   └── offline_dataset/          # Generated datasets
├── algorithms/                   # Offline RL algorithms
│   ├── OREO/                     # Soft Bellman optimization
│   └── ILQL/                     # Implicit Q-Learning
├── evaluate/                     # Evaluation scripts
│   ├── evaluate_multigpu.py      # Multi-GPU evaluation
│   └── evaluate_all_checkpoints.sh
├── checkpoints/                  # Model checkpoints
└── logs/                         # Training logs
```

## Training Pipeline

### Phase 1: Supervised Fine-Tuning (SFT)

Fine-tune Qwen2.5-0.5B-Instruct on math reasoning datasets:
- Orca-Math (200K problems)
- GSM8K (7.5K problems)
- MetaMath (395K problems)

### Phase 2: Trajectory Generation

Generate multiple solution trajectories per problem with varying temperatures. Each trajectory is labeled with binary reward (correct/incorrect).

Output format:
```json
{"prompt": "...", "completion": "<think>...</think>\n#### 42", "reward": 1.0, "ground_truth": "42"}
```

### Phase 3: Offline RL

Train using OREO or ILQL on generated trajectories:

| Algorithm | Method | Key Hyperparameters |
|-----------|--------|---------------------|
| OREO | Soft Bellman + Value Head | beta=1.5, kl_coef=0.5 |
| ILQL | Implicit Q-Learning + Expectile | tau=0.6, beta=0.1 |

## Model Output Format

The model generates responses in this format:

```
<think>
Sarah starts with 5 apples.
She buys 3 more, so she has 5 + 3 = 8 apples.
Then she gives 2 apples to her friend, leaving her with 8 - 2 = 6 apples.
</think>
#### 6
```

- `<think>` and `</think>` are special tokens
- Final answer follows `####` marker
- Answer is a single number (no units)

## Reward Model

Binary reward with exploitation penalties:

| Condition | Reward |
|-----------|--------|
| Correct + proper format | 1.0 |
| Correct, missing tags | 0.8 |
| Wrong answer | 0.0 |
| Multiple `####` markers | -2 × (n-1) |
| Multiple `<think>` tags | -(n-1) |

## Results

| Model | GSM8K Accuracy |
|-------|----------------|
| Qwen2.5-0.5B-Instruct (base) | ~41.6% |
| + SFT | ~39% |
| + OREO | ~46.4% |

## References

- **OREO**: Wang et al., "Offline Reinforcement Learning for LLM Multi-Step Reasoning", 2024
  [arXiv:2412.16145](https://arxiv.org/abs/2412.16145)

- **ILQL**: Snell et al., "Offline RL for Natural Language Generation with Implicit Language Q Learning", 2022
  [arXiv:2206.11871](https://arxiv.org/abs/2206.11871)

- **GSM8K**: Cobbe et al., "Training Verifiers to Solve Math Word Problems", 2021
  [arXiv:2110.14168](https://arxiv.org/abs/2110.14168)

- **Qwen2.5**: Qwen Team, "Qwen2.5 Technical Report", 2024
  [arXiv:2412.15115](https://arxiv.org/abs/2412.15115)
