#!/bin/bash

LOGFILE="train_main.log"

# Timestamp: start
date "+[%Y-%m-%d %H:%M:%S] Starting training..." | tee -a "$LOGFILE"

# Limit threads (PyTorch, MKL, OpenBLAS, OMP)
export OMP_NUM_THREADS=5
export MKL_NUM_THREADS=5
export OPENBLAS_NUM_THREADS=5
export PYTORCH_NUM_THREADS=5

# Limit CPU cores HARD (only cores 0–4 may be used)
taskset -c 0-4 nohup nice -n 0 python -u ./Code/main.py >> "$LOGFILE" 2>&1 &

# Timestamp: launched
date "+[%Y-%m-%d %H:%M:%S] Training launched." | tee -a "$LOGFILE"
echo "PID: $!" | tee -a "$LOGFILE"
