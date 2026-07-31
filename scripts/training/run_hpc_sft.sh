#!/usr/bin/env bash

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# SLURM launch script for drone LoRA SFT on Hamming HPC (A100/H100 nodes).
#
# Usage:
#   export DATA_ROOT=/path/to/data_samples/synthetic_drones/dataset/train
#   sbatch scripts/training/run_hpc_sft.sh
#
# Optional overrides:
#   DATA_ROOT, OUTPUT_DIR, NUM_GPUS, CHECKPOINT_PATH, MAX_TRAIN_STEPS

#SBATCH --job-name=drone_sft
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --time=24:00:00
#SBATCH --output=logs/drone_sft_%j.out
#SBATCH --error=logs/drone_sft_%j.err

set -euo pipefail

DATA_ROOT="${DATA_ROOT:-data_samples/synthetic_drones/dataset/train}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/drone_sft_lora}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-checkpoints/AH_multiview_diffusion.safetensors}"
NUM_GPUS="${NUM_GPUS:-4}"
MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-10000}"

mkdir -p logs "${OUTPUT_DIR}"

if [[ ! -d "${DATA_ROOT}" ]]; then
    echo "ERROR: DATA_ROOT does not exist: ${DATA_ROOT}" >&2
    exit 1
fi

if [[ ! -f "${CHECKPOINT_PATH}" ]]; then
    echo "ERROR: checkpoint not found: ${CHECKPOINT_PATH}" >&2
    exit 1
fi

VAL_ROOT="${VAL_DATA_ROOT:-${DATA_ROOT%/train}/val}"
VAL_FLAG=()
if [[ -d "${VAL_ROOT}" ]]; then
    VAL_FLAG=(--val_data_root "${VAL_ROOT}")
fi

echo "Launching drone SFT on ${NUM_GPUS} GPU(s)"
echo "  data_root=${DATA_ROOT}"
echo "  output_dir=${OUTPUT_DIR}"

accelerate launch --multi_gpu --num_processes "${NUM_GPUS}" --mixed_precision bf16 \
    -m asset_harvester.multiview_diffusion.training.train \
    --data_root "${DATA_ROOT}" \
    "${VAL_FLAG[@]}" \
    --checkpoint_path "${CHECKPOINT_PATH}" \
    --output_dir "${OUTPUT_DIR}" \
    --train_batch_size 1 \
    --gradient_checkpointing \
    --learning_rate 2e-5 \
    --lora_rank 16 \
    --max_train_steps "${MAX_TRAIN_STEPS}" \
    --checkpointing_steps 1000 \
    --validation_steps 500 \
    --report_to tensorboard
