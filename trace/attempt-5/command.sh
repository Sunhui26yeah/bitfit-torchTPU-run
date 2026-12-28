#!/bin/bash
# working directory: ~/bitfit/repo at 99eea65eb87a285b8fab9854d6b03556c5341261
export HF_HOME=~/bitfit/hf PYTHONUNBUFFERED=1
/home/huisun/bitfit/venv/bin/python run_glue.py --output-path /home/huisun/bitfit/runs/attempt-5/output --task-name rte --model-name bert-base-cased --fine-tune-type bitfit --learning-rate 1e-3 --gpu-device 0 
