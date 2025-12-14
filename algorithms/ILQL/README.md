# ILQL Training for Qwen2.5-0.5B-Instruct

Implicit Language Q-Learning (ILQL) implementation for improving mathematical reasoning (GSM8K) on Qwen2.5-0.5B-Instruct.

## Overview

ILQL is an offline reinforcement learning algorithm from the paper "Offline RL for Natural Language Generation with Implicit Language Q Learning" (Snell et al., ICLR 2023) that:
- Learns **Q(s,a) and V(s)** functions via dynamic programming
- Uses **expectile regression** for V-function to handle distribution shift
- Applies **advantage-weighted behavioral cloning** for policy updates
- Supports **Conservative Q-Learning (CQL)** regularization for staying in-distribution

## Environment Requirements

- PyTorch 1.12.1
- transformers 4.45.0
- accelerate 0.26.0
- 4x NVIDIA A5000 (24GB) GPUs

## File Structure

```
offline_rl/ILQL/
├── config.py              # Training configuration
├── train_ilql.py          # Main training script
├── ilql_trainer.py        # Core ILQL trainer class
├── ilql_model.py          # Model with Q and V heads
├── data_loader.py         # Data loading utilities
├── reward_functions.py    # Reward computation
├── launch_train.sh        # Multi-GPU training script
└── README.md              # This file

generate_trajectories/     # Phase 1 trajectory generation (shared)
├── generate_trajectories_ilql.py         # Single-GPU generation
├── generate_trajectories_ilql_multiproc.py # Multi-process generation
├── launch_generate_ilql.sh       # Launch script
└── launch_generate_ilql_multiproc.sh  # Multi-proc launch script
```

## Quick Start

### Phase 1: Generate Offline Trajectories

```bash
cd generate_trajectories

# Use default settings (latest SFT checkpoint, full dataset)
./launch_generate_ilql_multiproc.sh

# Custom checkpoint
CHECKPOINT=/path/to/checkpoint ./launch_generate_ilql_multiproc.sh

# Quick test with limited samples
MAX_SAMPLES=100 NUM_TRAJECTORIES=4 ./launch_generate_ilql_multiproc.sh
```

### Phase 2: ILQL Training

```bash
# Use default settings
./launch_train.sh

# Custom hyperparameters
TAU=0.7 BETA=1.0 ./launch_train.sh

# Quick test
NUM_EPOCHS=1 ./launch_train.sh
```

### Single GPU (Testing)

```bash
python train_ilql.py --per_device_batch_size 4 --gradient_accumulation_steps 16
```

### Custom Configuration

```bash
accelerate launch --num_processes=4 train_ilql.py \
    --model_path /home/hsshin/allganize/checkpoints/sft_cold_start/checkpoint-1410 \
    --learning_rate 1e-5 \
    --tau 0.7 \
    --beta 1.0 \
    --gamma 0.99 \
    --two_qs \
    --use_cql \
    --cql_alpha 0.005 \
    --per_device_batch_size 8 \
    --num_epochs 3
```

## Hyperparameters

### ILQL Algorithm

| Parameter | Default | Description |
|-----------|---------|-------------|
| `tau` | 0.7 | Expectile parameter for V-loss (0.5=mean, >0.5=optimistic) |
| `gamma` | 0.99 | Discount factor for TD updates |
| `beta` | 1.0 | Temperature for advantage-weighted BC |
| `two_qs` | True | Use double Q-learning for stability |
| `target_update_rate` | 0.005 | Polyak averaging rate for target network |
| `use_cql` | True | Enable Conservative Q-Learning |
| `cql_alpha` | 0.005 | CQL regularization coefficient |

### Training

| Parameter | Default | Description |
|-----------|---------|-------------|
| `learning_rate` | 1e-5 | Base model learning rate |
| `q_head_lr` | 5e-5 | Q-head learning rate |
| `v_head_lr` | 5e-5 | V-head learning rate |
| `per_device_batch_size` | 8 | Batch size per GPU |
| `gradient_accumulation_steps` | 8 | Steps for gradient accumulation |
| `num_epochs` | 3 | Number of training epochs |
| `max_seq_length` | 1280 | Maximum sequence length |

### Generation

| Parameter | Default | Description |
|-----------|---------|-------------|
| `num_trajectories` | 16 | Trajectories per problem |
| `temperature` | 1.0 | Generation temperature |
| `top_p` | 0.95 | Top-p sampling |
| `max_new_tokens` | 1024 | Maximum new tokens to generate |

## ILQL Algorithm

### Training Components

1. **V-Loss (Expectile Regression)**:
   ```
   L_tau(u) = |tau - 1(u < 0)| * u^2
   V-loss = L_tau(Q(s,a) - V(s))
   ```

2. **Q-Loss (Temporal Difference)**:
   ```
   Q-loss = E[(r + gamma*V(s') - Q(s,a))^2]
   ```

3. **Policy Loss (Advantage-Weighted BC)**:
   ```
   Policy-loss = -E[exp(beta * (Q(s,a) - V(s))) * log pi(a|s)]
   ```

4. **CQL Loss (Conservative Q-Learning)**:
   ```
   CQL-loss = E[log(sum_a exp(Q(s,a))) - Q(s, a_data)]
   ```

### Training Loop

1. **Forward pass**: Compute logits, Q-values, V-values
2. **Compute losses**: V-loss, Q-loss, Policy-loss, CQL-loss
3. **Backward pass**: Update policy network
4. **Target update**: Polyak averaging of target network

## Memory Optimization

- **Gradient Checkpointing**: Enabled by default
- **Separate Learning Rates**: Higher LRs for Q/V heads (5e-5) vs base model (1e-5)
- **Left Padding**: Efficient batching for variable-length sequences
- **Target Network in Eval Mode**: No gradient computation

## Output

Checkpoints are saved to `/home/hsshin/allganize/checkpoints/ilql/`:
- `checkpoint-{step}/` - Intermediate checkpoints
- `checkpoint-best/` - Best validation accuracy
- `final/` - Final model

## Monitoring

Training logs with TensorBoard:

```bash
tensorboard --logdir /home/hsshin/allganize/logs/ilql_logs
```

## Differences from Other Algorithms

| Aspect | ILQL | GRPO | OREO |
|--------|------|------|------|
| Training | Offline | Online | Offline |
| Value Function | Q(s,a) + V(s) | None (group baseline) | V(s) only |
| Policy Update | Advantage-weighted BC | Policy gradient | Soft Bellman |
| Reference Model | Target network | Frozen copy for KL | None |
| Key Innovation | Expectile regression | Group-relative advantages | Soft Bellman optimization |

## References

- **Paper**: "Offline RL for Natural Language Generation with Implicit Language Q Learning" (Snell et al., ICLR 2023)
- **ArXiv**: https://arxiv.org/abs/2206.11871
- **Project Page**: https://sea-snell.github.io/ILQL_site/
- **Official Code**: https://github.com/Sea-Snell/Implicit-Language-Q-Learning
