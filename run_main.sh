#!/bin/bash
date "+[%Y-%m-%d %H:%M:%S] Starting training..." | tee -a train_main.log
nohup nice -n 5 python ./code/main.py >> train_main.log 2>&1 &
date "+[%Y-%m-%d %H:%M:%S] Training launched." | tee -a train_main.log
