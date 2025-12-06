#!/bin/bash

LOGFILE="train_main.log"

# Timestamp: start
date "+[%Y-%m-%d %H:%M:%S] Starting training..." | tee -a "$LOGFILE"

export OMP_NUM_THREADS=5 MKL_NUM_THREADS=5 OPENBLAS_NUM_THREADS=5

# Start Python unbuffered + nice + nohup
nohup nice -n 0 python -u ./Code/main.py >> "$LOGFILE" 2>&1 &

# Timestamp: launched
date "+[%Y-%m-%d %H:%M:%S] Training launched." | tee -a "$LOGFILE"

# Optional: toon PID
echo "PID: $!" | tee -a "$LOGFILE"
