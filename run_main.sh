#!/bin/bash
LOGFILE="train_main.log"
PIDFILE="train_main.pid"

date "+[%Y-%m-%d %H:%M:%S] Starting training..." | tee -a "$LOGFILE"

nohup nice -n 5 python ./Code/main.py >> "$LOGFILE" 2>&1 &
PID=$!
echo $PID > "$PIDFILE"
date "+[%Y-%m-%d %H:%M:%S] Training launched with PID $PID." | tee -a "$LOGFILE"

# Subshell die het proces in de gaten houdt
(
    wait $PID
    EXIT_CODE=$?
    if [ $EXIT_CODE -eq 0 ]; then
        date "+[%Y-%m-%d %H:%M:%S] Training finished successfully (PID $PID)." >> "$LOGFILE"
    else
        date "+[%Y-%m-%d %H:%M:%S] Training exited with code $EXIT_CODE (PID $PID)." >> "$LOGFILE"
    fi
) &
