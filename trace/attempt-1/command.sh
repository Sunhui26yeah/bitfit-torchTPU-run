#!/bin/bash
# working directory: ~/bitfit/repo on the TPU VM, at the head of this branch when the attempt was launched
export HF_HOME=~/bitfit/hf PYTHONUNBUFFERED=1
~/bitfit/venv/bin/python run_glue.py --output-path ~/bitfit/runs/attempt-1/output --task-name rte --model-name bert-base-cased --fine-tune-type bitfit --learning-rate 1e-3 --gpu-device 0 --epochs 1
