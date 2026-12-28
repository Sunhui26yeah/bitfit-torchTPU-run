#!/bin/bash
# working directory: ~/bitfit/repo at 113d698b6a0929bfeb8e6b8bddb93e4705b955cd
export HF_HOME=~/bitfit/hf PYTHONUNBUFFERED=1
/home/huisun/bitfit/venv/bin/python run_glue.py --output-path /home/huisun/bitfit/runs/attempt-4/output --task-name rte --model-name bert-base-cased --fine-tune-type bitfit --learning-rate 1e-3 --gpu-device 0 --epochs 1
