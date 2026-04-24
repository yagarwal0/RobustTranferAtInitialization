# config.py

import torch

# --- General Settings ---
DATASET_NAME = 'cifar10'
MODEL_NAME = 'VGG19' # VGG16,VGG19,WideResNet ResNet56, ResNet20, resnet34_8x, resnet18_8x
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
SEED = 42
PRETRAINED = False

# --- Data Loading ---
DATA_ROOT = './data'
BATCH_SIZE = 128
NUM_WORKERS = 4

# --- YOPO Pruning Settings ---
N_COMPONENTS = 7
NFM_MAX_ITER = 200
CONSTRAINED = False # Collaps avoidance Constrained (need if s>95)

# Sparsity levels for the measure_sparsity experiment
SPARSITY_LEVELS = [20, 50, 70, 80, 90, 95, 98]
THRESHOLD_TYPES = ['mad', 'std']
# Single
# SPARSITY_LEVELS = [44.7]
# THRESHOLD_TYPES = ['mad']
GLOBAL = True

# For init_independent.py
SEEDS_FOR_INIT_INDEPENDENCE = [11, 12, 13]
I3_SPARSITY_GOAL = 95

# For transferbility.py
MASK_TRANSFER = True # Default: True, Once-Only saliency; False may increase the accuracy
ARC_LIST = ["VGG16, resnet18_8x"] # VGG16, VGG19, resnet18_8x, resnet34_8x
DATASET_LIST = ["cifar10", "cifar100", "tinyimagenet"]
TRANSFER_THRESHOLD_TYPE = "mad" # or std
TRANSFER_SPARSITY_GOAL = 90.0 # any value


# --- Training Settings ---
EPOCHS = 200
LEARNING_RATE = 0.1
MOMENTUM = 0.9
WEIGHT_DECAY = 5e-4

# --- Directories ---
EXP_DIR_BASE = "experiments"
