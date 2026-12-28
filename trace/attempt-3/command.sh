#!/bin/bash
# working directory: ~/bitfit/repo at bf5dde8b2a4523b11966735730acbce4e1da7332
export HF_HOME=~/bitfit/hf PYTHONUNBUFFERED=1
/home/huisun/bitfit/venv/bin/python run_glue.py --output-path /home/huisun/bitfit/runs/attempt-3/output --task-name rte --model-name bert-base-cased --fine-tune-type bitfit --learning-rate 1e-3 --gpu-device 0 --epochs 1
