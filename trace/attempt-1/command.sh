#!/bin/bash
# working directory: ~/bitfit/repo at ce49fa624600d2aad7993701145742d062f9f16f
export HF_HOME=~/bitfit/hf PYTHONUNBUFFERED=1
/home/huisun/bitfit/venv/bin/python run_glue.py --output-path /home/huisun/bitfit/runs/attempt-1/output --task-name rte --model-name bert-base-cased --fine-tune-type bitfit --learning-rate 1e-3 --gpu-device 0 --epochs 1
