# config.py

import torch

# --- General Settings ---
DATASET_NAME = 'tinyimagenet' # caltech101
MODEL_NAME = 'ResNet18' # ResNet18, ResNet34, ResNet50, ResNet101
INPUT_SHAPE=(3, 64, 64)

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
SEED = 42
PRETRAINED = False

# --- Data Loading ---
# DATA_ROOT = './data/data_caltech101'
DATA_ROOT = './data/tiny-imagenet-200'

BATCH_SIZE = 128
NUM_WORKERS = 8

# --- YOPO Pruning Settings ---
N_COMPONENTS = 7 # 5, 7, 14
NFM_MAX_ITER = 200 # (200 to 300)
MASK_TRANSFER = False # Default: True, Once-Only saliency; False may increase the accuracy slightly
CONSTRAINED = True # Collaps avoidance Constrained (need if sparsity >95)

# Sparsity levels for the measure_sparsity experiment
GLOBAL = True
SPARSITY_LEVELS = [68, 90, 96, 99]
THRESHOLD_TYPES = ['mad', 'std']


# For init_independent.py
SEEDS_FOR_INIT_INDEPENDENCE = [1, 2, 3, 4, 5]
I3_SPARSITY_GOAL = 95


# --- NPB equivalent Training Settings (for fair comparison) ---
EPOCHS = 100
LEARNING_RATE = 0.01
MOMENTUM = 0.9
WEIGHT_DECAY = 1e-4

# --- Directories ---
EXP_DIR_BASE = "experiments"
