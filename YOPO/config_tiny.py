# config.py

import torch

# --- General Settings ---
DATASET_NAME = 'tinyimagenet' # caltech101
MODEL_NAME = 'ResNet18' # ResNet18, ResNet34, ResNet50, ResNet101
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
SEED = 42
PRETRAINED = False

# --- Data Loading ---
# DATA_ROOT = './data/data_caltech101'
DATA_ROOT = './data/tiny-imagenet-200'

BATCH_SIZE = 256
NUM_WORKERS = 8

# --- YOPO Pruning Settings ---
N_COMPONENTS = 7 # 7, 14
NFM_MAX_ITER = 200 # 200, 300
MASK_TRANSFER = True # Default: True, Once-Only saliency; False may increase the accuracy
CONSTRAINED = False # Collaps avoidance Constrained (need if s>95)


# Sparsity levels for the measure_sparsity experiment
GLOBAL = True
SPARSITY_LEVELS = [20, 48.8, 67.2, 79, 93.1]
THRESHOLD_TYPES = ['mad', 'std']

# Single
# SPARSITY_LEVELS = [90]
# THRESHOLD_TYPES = ['mad']

# For init_independent.py
SEEDS_FOR_INIT_INDEPENDENCE = [1, 2, 3, 4, 5]
I3_SPARSITY_GOAL = 95


# --- Training Settings ---
EPOCHS = 200
LEARNING_RATE = 0.1
MOMENTUM = 0.9
WEIGHT_DECAY = 5e-4

# # --- Finetune Settings (with Pretrain true)---
# EPOCHS = 40
# LEARNING_RATE = 0.001
# MOMENTUM = 0.9
# WEIGHT_DECAY = 5e-4


# --- Directories ---
EXP_DIR_BASE = "experiments"
