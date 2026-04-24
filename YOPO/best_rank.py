# best_rank.py

import os
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
import copy

from config import *
from models.vgg import VGG
from datasets.cifar100 import get_cifar100_loaders
from datasets.cifar10 import get_cifar10_loaders
from pruning.yopo_utils import *
from training.trainer import *
from utils.helpers import *
from utils.logger import Logger

def main():
    """
    Find the best NMF rank (k) for fixed Sparsity.
    """
    set_seed(SEED)
    # --- 1. Load Dataset and Set Model Configuration ---
    if DATASET_NAME == 'cifar100':
        print(f"Configuration: Loading CIFAR-100 dataset...")
        train_loader, test_loader = get_cifar100_loaders(batch_size=BATCH_SIZE)
        num_classes = 100
    elif DATASET_NAME == 'cifar10':
        print(f"Configuration: Loading CIFAR-10 dataset...")
        train_loader, test_loader = get_cifar10_loaders(batch_size=BATCH_SIZE)
        num_classes = 10
    else:
        raise ValueError(f"Unsupported dataset: '{DATASET_NAME}'. Please use 'cifar10' or 'cifar100' in config.py.")

    # ranks_to_test = [3]
    fixed_std_factor = 1.62
    ranks_to_test = [2, 5, 7, 9, 11, 14, 17]
    threshold_type = 'mad'  # Or 'std'
    sparsity_goal = 90  # A fixed sparsity for comparison

    for k in ranks_to_test:
        print(f"--- Testing NMF Rank k={k} ---")
        exp_dir = os.path.join(EXP_DIR_BASE, f"best_rank_{MODEL_NAME}_s{sparsity_goal}", f"rank_{k}_{NFM_MAX_ITER}")
        os.makedirs(exp_dir, exist_ok=True)
        logger = Logger(exp_dir, "log.txt")
        logger.start()

        model = VGG(MODEL_NAME, num_classes=num_classes)
        score_cache = compute_score(model, n_components=k, nfm_max_iter=NFM_MAX_ITER)
        last_layer = get_last_linear_layer(model)
        print(f"Verify: Last linear Layer of {MODEL_NAME} is ", last_layer)
        model = convert_to_masked(model, last_layer)
        model = model.to(DEVICE)

        # Apply a fixed pruning to compare ranks fairly
        if GLOBAL:   
            apply_nmf_masks_global(model, score_cache, threshold_type, std_factor=fixed_std_factor) # Fixed factor
        else:
            apply_nmf_masks(model, score_cache, threshold_type, std_factor=fixed_std_factor) # Fixed factor
        
        count_zeros_in_model(model)

        optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4, nesterov=True)

        scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS)
        best_acc = 0

        for epoch in range(EPOCHS):
            train_with_mask(model, train_loader, optimizer, scheduler, DEVICE)
            acc = test(model, test_loader, DEVICE)
            if acc > best_acc:
                best_acc = acc
            print(f"Epoch {epoch} | Test Acc: {acc:.2f}% | Best Acc: {best_acc:.2f}%")

        print(f"Final Best Accuracy for k={k}: {best_acc * 100:.2f}%")
        logger.stop()

if __name__ == '__main__':
    main()