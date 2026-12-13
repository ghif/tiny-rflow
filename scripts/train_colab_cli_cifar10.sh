#!/usr/bin/env bash
set -e

SESSION=cifar10-demo

# 1. Provision a named Colab TPU session.
colab new -s "$SESSION" --tpu v5e1

# 2. Put the project code on the Colab runtime.
echo '!git clone https://github.com/ghif/tiny-rflow.git /content/tiny-rflow' \
  | colab exec -s "$SESSION"

# 3. Install PyTorch and the project's basic dependencies.
echo '!pip install torch torchvision pyyaml matplotlib pillow' \
  | colab exec -s "$SESSION"

# 4. Install TorchTPU so PyTorch can use the TPU runtime.
echo '!pip install torch_tpu --extra-index-url https://download.pytorch.org/whl/cpu' \
  | colab exec -s "$SESSION"

# 5. Train CIFAR-10. The config sets device=tpu and compile=true.
echo '!cd /content/tiny-rflow && python scripts/train.py --config configs/cifar10_tpu.yaml' \
  | colab exec -s "$SESSION" --timeout 600

# 6. Download the checkpoint and save an execution log locally.
mkdir -p outputs/cifar10_tpu
colab download -s "$SESSION" \
  /content/tiny-rflow/outputs/cifar10_tpu/ckpt_1rf.pt \
  outputs/cifar10_tpu/ckpt_1rf.pt



colab log -s "$SESSION" --output cifar10_training.ipynb

# 7. Release the TPU session.
colab stop -s "$SESSION"
