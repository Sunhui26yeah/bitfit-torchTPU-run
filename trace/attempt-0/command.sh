#!/bin/bash
# working directory: ~ on the TPU VM
set -ex
mkdir -p ~/bitfit && cd ~/bitfit
[ -d repo ] || git clone -q https://github.com/Sunhui26yeah/bitfit-torchTPU-run repo
python3.12 -m venv venv
venv/bin/python -m pip install -q -U pip uv
venv/bin/python -m pip install -q torch_tpu==0.3.0 --extra-index-url https://download.pytorch.org/whl/cpu
venv/bin/python -m uv pip install -q --python venv/bin/python transformers==4.46.3 datasets==3.1.0 scipy scikit-learn matplotlib seaborn
venv/bin/python -m pip check || true
venv/bin/python -m pip list 2>/dev/null | grep -i -E "^(torch|numpy|transformers|tokenizers|datasets|jax|libtpu|scipy|scikit|seaborn|matplotlib)"
venv/bin/python -c "from transformers.optimization import AdamW; print('AdamW ok')"
