#!/bin/bash
# working directory: ~/bitfit/repo at 12e6fb803e8c0ae24a62851e5db27770ec63b21d
export HF_HOME=~/bitfit/hf PYTHONUNBUFFERED=1
/home/huisun/bitfit/venv/bin/python run_glue.py --output-path /home/huisun/bitfit/runs/gpu_smoke/output --task-name rte --model-name bert-base-cased --fine-tune-type bitfit --learning-rate 1e-3 --gpu-device 0 --epochs 1
