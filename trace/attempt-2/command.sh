#!/bin/bash
# working directory: ~/bitfit/repo at d39f6c2bc03f058af9ae3b090ab12dc597122e51
export HF_HOME=~/bitfit/hf PYTHONUNBUFFERED=1
/home/huisun/bitfit/venv/bin/python run_glue.py --output-path /home/huisun/bitfit/runs/attempt-2/output --task-name rte --model-name bert-base-cased --fine-tune-type bitfit --learning-rate 1e-3 --gpu-device 0 --epochs 1
