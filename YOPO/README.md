# YOPO
We propose a zero-shot, data-free neural network pruning at initialization method that uses low-rank residuals to compute a once-only saliency, yielding transferable supermasks across datasets and sparsity budgets.

---

## 🔧 Installation
Set up the environment using:
```bash
conda create -n yopo python=3.11 -y
conda activate yopo
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt

# Our requirements.txt pins CUDA 11.8 builds (torch==2.6.0+cu118, etc.). You can install any suitable version based on your CUDA builds.
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu118
```

---

## ⚙️ Configuration
Modify dataset-specific parameters (first) in:
- `config_tiny.py`
- `config_cifar.py`

---

## 📉 Sparsity Measurement (DTI across sparsity budgets)
Run the following scripts to measure sparsity:
```bash
#CIFAR V16/19; RN/18/34; RN/20/56
python measure_sparsity_cifar.py

#TinyIN RN/18/34/50/101/152 (64x64) as SOTA followed this, so we do too for fairness 
python measure_sparsity_tiny.py

# RN/18/34/50/101/152 (224x224) recommended for best accuracy
python measure_sparsity_tiny_224x224.py 

# Full ImageNet V16/19; RN/18/34/50/101/152
python measure_sparsity_imagenet.py ./data/imagenet --gpu 0 -a resnet50 --n-components 14 --nfm-max-iter 300 --sparsity-levels 50 --use-global --ft-epochs 100 --ft-lr 0.1 --ft-batch-size 256 --ft-workers 16
```

---

## 🔄 DTI (Dataset Transferability Index)
```bash
# D -> D1 > D2 > D3
python transferability.py
```

---

## 🧪 Ablation Study
```bash
python init_independent_cifar.py
python best_rank.py
```

## 📉 Sparsity Measurement + FLOPs + Prune Time (Comparision with NPB)
Run the following scripts to measure sparsity:
```bash

#TinyIN RN/18/34/50/101/152 
python measure_sparsity_tiny_compare_npb.py
```
All Done
---
