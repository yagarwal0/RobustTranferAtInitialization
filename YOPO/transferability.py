# measure_sparsity.py

import os
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
import copy
import time


from config_cifar import *
# Models
import torchvision.models as models
from models.vgg import VGG
from models.resnet20 import resnet20
from models.cifarresnet import ResNet56
from models.resnet_8x import ResNet18_8x, ResNet34_8x
from models.wideresnet import WideResNet
# Datsets
from datasets.cifar100 import get_cifar100_loaders
from datasets.cifar10 import get_cifar10_loaders
from datasets.tinyimagenet import get_tinyimagenet_loaders

#YOPO 
from pruning.yopo_utils import *
from training.trainer import *
from utils.helpers import *
from utils.logger import Logger

# fetch trasferbility settings from config 
threshold_type = TRANSFER_THRESHOLD_TYPE
sparsity_goal = TRANSFER_SPARSITY_GOAL

def get_model(model_name: str, num_classes: int, pretrained: bool = False):
    """
    Acts as a factory to instantiate a model based on its name.

    This function supports a mix of standard torchvision models and custom models
    defined in the project's `models` directory. It automatically adapts the final
    classification layer of torchvision models to the specified number of classes.

    Args:
        model_name (str): The name of the model architecture (e.g., 'ResNet18', 'VGG19').
                          The function is case-insensitive.
        num_classes (int): The number of output classes for the final layer.
        pretrained (bool): If True, load weights pre-trained on ImageNet for
                           supported torchvision models.

    Returns:
        torch.nn.Module: An instance of the requested model.
        
    Raises:
        ValueError: If the model_name is not recognized.
    """
    # Normalize name for case-insensitive matching
    model_name_lower = model_name.lower()
    print(f"Loading model: '{model_name}' | Pre-trained: {pretrained} | Classes: {num_classes}")

    # --- Step 2: Handle Custom Models First ---
    # These checks are for models with specific names that don't follow torchvision's naming.
    
    if model_name_lower == 'resnet20':
        if pretrained: warnings.warn(f"'{model_name}' does not support pre-trained weights.")
        return resnet20(num_classes=num_classes)
        
    elif model_name_lower == 'resnet56':
        if pretrained: warnings.warn(f"'{model_name}' does not support pre-trained weights.")
        return resnet56(num_classes=num_classes)

    elif model_name_lower == 'resnet18_8x':
        if pretrained: warnings.warn(f"'{model_name}' does not support pre-trained weights.")
        return ResNet18_8x(num_classes=num_classes)

    elif model_name_lower == 'resnet34_8x':
        if pretrained: warnings.warn(f"'{model_name}' does not support pre-trained weights.")
        return ResNet34_8x(num_classes=num_classes)

    elif model_name_lower == 'wideresnet':
        if pretrained: warnings.warn(f"'{model_name}' does not support pre-trained weights.")
        return WideResNet(num_classes=num_classes) # WideResNet-28-10 (default)

    # --- Step 3: Handle Standard Torchvision Models ---

    # For VGG, the user might have a custom implementation. We prioritize the
    # pre-trained torchvision version if requested.
    if 'vgg' in model_name_lower and pretrained:
        # Fall through to the generic torchvision handler below
        pass
    elif 'vgg' in model_name_lower:
        # Use the custom VGG class, passing the full model name (e.g., 'vgg16')
        return VGG(model_name, num_classes=num_classes)

    # Generic handler for any model available in `torchvision.models`
    if hasattr(models, model_name_lower):
        model = getattr(models, model_name_lower)(pretrained=pretrained)

        # Adapt the final classification layer
        if 'resnet' in model_name_lower or 'resnext' in model_name_lower:
            num_ftrs = model.fc.in_features
            model.fc = nn.Linear(num_ftrs, num_classes)
        
        elif 'vgg' in model_name_lower or 'alexnet' in model_name_lower:
            num_ftrs = model.classifier[-1].in_features
            model.classifier[-1] = nn.Linear(num_ftrs, num_classes)
            
        else:
            raise NotImplementedError(f"Final layer adaptation for torchvision's '{model_name}' is not implemented yet.")
            
        return model

    # --- Step 4: Handle Failure ---
    raise ValueError(f"Model name '{model_name}' is not recognized.")

    
def main():
    """
    Main function to run the sparsity measurement experiment.
    """
    opt_std_factor = 1.5 # initial value -1.0 = 20%

    for arc_type in ARC_LIST:
        MODEL_NAME = arc_type # update 
        set_seed(SEED)
        # --- 1.Init a model ---
        model = get_model(MODEL_NAME, num_classes=100, pretrained=PRETRAINED)
        model = model.to(DEVICE)

        # --- 2.Compute Score ---
        print("Computing weight importance scores...")
        score_cache = compute_score(model, n_components=N_COMPONENTS, nfm_max_iter=NFM_MAX_ITER)

        # --- 3. Convert to Masked Model ---
        last_layer = get_last_linear_layer(model)
        print(f"Verify: Last linear Layer of {MODEL_NAME} is ", last_layer)
        model = convert_to_masked(model, last_layer)
        model = model.to(DEVICE)

        # --- 4. Find Optimal STD Factor  ---
        print(f"Finding optimal std_factor for {sparsity_goal}% sparsity...")
        if GLOBAL:
            opt_std_factor = find_optimal_std_factor_global(model, score_cache, sparsity_goal, threshold_type, std_factor_range=(opt_std_factor, 6.0))
        else:
            opt_std_factor = find_optimal_std_factor(model, score_cache, sparsity_goal, threshold_type, std_factor_range=(opt_std_factor, 6.0))

        if opt_std_factor is None:
            print("Could not find optimal std_factor. Skipping.")
            continue

        for dataset in DATASET_LIST:
            # update
            DATASET_NAME = dataset 
            # --- 1. Load Dataset and Set Model Configuration ---
            if DATASET_NAME == 'cifar100':
                print(f"Configuration: Loading CIFAR-100 dataset...")
                train_loader, test_loader = get_cifar100_loaders(batch_size=BATCH_SIZE)
                num_classes = 100
            elif DATASET_NAME == 'cifar10':
                print(f"Configuration: Loading CIFAR-10 dataset...")
                train_loader, test_loader = get_cifar10_loaders(batch_size=BATCH_SIZE)
                num_classes = 10
            elif DATASET_NAME == 'tinyimagenet':
                train_loader, test_loader, num_classes = get_tinyimagenet_loaders(
                    batch_size=BATCH_SIZE,
                    data_dir='./data/tiny-imagenet-200',
                    transform_type="cifar"
                )
            else:
                raise ValueError(f"Unsupported dataset: '{DATASET_NAME}'. Please use 'cifar10' or 'cifar100' in config.py.")

            print(f"--- Running Trasferbility Experiment: Threshold={threshold_type}, Dataset={DATASET_NAME}% ---")

            # --- 1. Setup Experiment Directory and Logger ---
            if GLOBAL:
                exp_dir = os.path.join(EXP_DIR_BASE, f"transferbility_global_{MODEL_NAME}_s{sparsity_goal}",
                                   f"threshold_{threshold_type}_{DATASET_NAME}")
            else:
                exp_dir = os.path.join(EXP_DIR_BASE, f"transferbility_{MODEL_NAME}_s{sparsity_goal}",
                                   f"threshold_{threshold_type}_{DATASET_NAME}")
            os.makedirs(exp_dir, exist_ok=True)
            logger = Logger(exp_dir, filename=f"log.txt")
            logger.start()

            # --- 2. Load Model and Compute Score ---
            set_seed(SEED) # keep the seed fix to study the effect of trasferability only
            model = get_model(MODEL_NAME, num_classes=num_classes, pretrained=PRETRAINED)
            if MASK_TRANSFER == False:
                # Re-compute the score
                print(f"Mask Transfer {MASK_TRANSFER}, Re-computing weight importance scores...")
                score_cache = compute_score(model, n_components=N_COMPONENTS, nfm_max_iter=NFM_MAX_ITER)

            # --- 3. Convert to Masked Model ---
            last_layer = get_last_linear_layer(model)
            print(f"Verify: Last linear Layer of {MODEL_NAME} is ", last_layer)
            model = convert_to_masked(model, last_layer)
            model = model.to(DEVICE)
            
            # As sparsity_goal is fixed
            print(f"Re-using optimal std_factor for {DATASET_NAME}% dataset : {opt_std_factor}")
            if GLOBAL:
                if CONSTRAINED:                                    
                    apply_nmf_masks_global_constrained(model, score_cache, threshold_type=threshold_type, std_factor=opt_std_factor)
                else:
                    apply_nmf_masks_global(model, score_cache, threshold_type=threshold_type, std_factor=opt_std_factor) 
            else:
                apply_nmf_masks(model, score_cache, threshold_type=threshold_type, std_factor=opt_std_factor)             
            
            print("Initial pruning statistics:")
            count_zeros_in_model(model)

            # --- 5. Train the Pruned Model ---
            optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4, nesterov=True)
            scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS)
            best_acc = 0
            best_model_state_dict = None

            print("Starting training of the pruned model...")
            for epoch in range(EPOCHS):
                start_time = time.time()
                train_with_mask(model, train_loader, optimizer, scheduler, DEVICE) # sparsity_goal > 0
                # train(model, train_loader, optimizer, scheduler, DEVICE)
                acc = test(model, test_loader, DEVICE)
                end_time = time.time()

                if acc > best_acc:
                    best_acc = acc
                    best_model_state_dict = copy.deepcopy(model.state_dict())
                print(f"Epoch {epoch} | Test Acc: {acc:.2f}% | Best Acc: {best_acc:.2f}% | Time: {end_time - start_time:.2f}s")

            print("Training finished!")
            print(f"Best model accuracy: {best_acc :.2f}%")

            # --- 6. Save the Pruned Model ---
            if best_model_state_dict:
                model.load_state_dict(best_model_state_dict)
                # Load an empty model and copy the pruned weights
                regular_model = get_model(MODEL_NAME, num_classes=num_classes, pretrained=PRETRAINED)
                copy_the_weights_to_regular_model(model, regular_model)
                save_path = os.path.join(exp_dir, f"{DATASET_NAME}_{MODEL_NAME}_s{sparsity_goal}_best.pth")
                torch.save(regular_model.state_dict(), save_path)
                print(f"Pruned model saved to {save_path}")

            # --- 7. Log Final Statistics ---
            print("\nFinal Pruning Statistics:")
            print_pruning_statistics(model)
            print_layer_pruning_statistics(model)

            logger.stop()
            print(f"--- Experiment Finished: Threshold={threshold_type}, Sparsity={sparsity_goal}% ---")

if __name__ == '__main__':
    main()
