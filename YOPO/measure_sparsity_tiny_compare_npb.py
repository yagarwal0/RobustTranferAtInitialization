# measure_sparsity.py

import os
import torch
import torch.optim as optim
# from torch.optim.lr_scheduler import CosineAnnealingLR
import copy
import time

from config_tiny_npb import *
# from models.resnet_imagenet_style import * 
from models.tinyimagenet_resnet import resnet18
# from datasets.caltech101 import get_caltech101_loaders
from datasets.tinyimagenet import get_tinyimagenet_loaders
from pruning.yopo_utils import *
from training.trainer import *
from utils.helpers import *
from utils.logger import Logger
from utils import metrics # FLOPS count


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
    
    if model_name_lower == 'resnet18':
        if pretrained: warnings.warn(f"'{model_name}' does not support pre-trained weights.")
        return resnet18(input_shape = INPUT_SHAPE,
                        num_classes=num_classes,
                        dense_classifier=False, 
                        pretrained=False)
        
    elif model_name_lower == 'resnet34':
        if pretrained: warnings.warn(f"'{model_name}' does not support pre-trained weights.")
        return resnet34(num_classes=num_classes)

    elif model_name_lower == 'resnet50':
        if pretrained: warnings.warn(f"'{model_name}' does not support pre-trained weights.")
        return resnet50(num_classes=num_classes)

    elif model_name_lower == 'resnet101':
        if pretrained: warnings.warn(f"'{model_name}' does not support pre-trained weights.")
        return resnet101(num_classes=num_classes)

    elif model_name_lower == 'resnet152':
        if pretrained: warnings.warn(f"'{model_name}' does not support pre-trained weights.")
        return resnet152(num_classes=num_classes) 

    # --- Step 3: Handle Standard Torchvision Models ---
    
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
    elif DATASET_NAME == 'tinyimagenet':
        train_loader, test_loader, num_classes = get_tinyimagenet_loaders(
            batch_size=BATCH_SIZE,
            data_dir=DATA_ROOT,
            transform_type="tinyimagenet"
            
        )
    elif DATASET_NAME == 'caltech101':
        train_loader, test_loader, num_classes = get_caltech101_loaders(
            batch_size=BATCH_SIZE,
            data_dir=DATA_ROOT
        )
    else:
        raise ValueError(f"Unsupported dataset: '{DATASET_NAME}'. Please add this dataset")

    # --- 2. Load Model ---
    model = get_model(
        model_name=MODEL_NAME,
        num_classes=num_classes,
        pretrained=PRETRAINED
    )
    
    opt_std_factor = -0.8 # initial value low s -0.8 (default), higher s
    
    
    # --- 2.Compute Score ---
    print("Computing weight importance scores...")
    pruning_start_time = time.time()
    score_cache = compute_score(model, n_components=N_COMPONENTS, nfm_max_iter=NFM_MAX_ITER)
    pruning_end_time = time.time()
    pruning_time = pruning_end_time - pruning_start_time
    print("The once-only score compute time is: \t", pruning_time)


    for threshold_type in THRESHOLD_TYPES:
        for sparsity_goal in SPARSITY_LEVELS:
            print(f"--- Running Experiment: Threshold={threshold_type}, Global Sparsity={GLOBAL}, Sparsity={sparsity_goal}% ---")

            # --- 1. Setup Experiment Directory and Logger ---
            if GLOBAL:
                exp_dir = os.path.join(EXP_DIR_BASE, f"comp_NPB_measure_global_sparsity_{MODEL_NAME}_{DATASET_NAME}",
                                   f"threshold_{threshold_type}_sparsity_{sparsity_goal}")
            else:
                exp_dir = os.path.join(EXP_DIR_BASE, f"comp_NPB_measure_sparsity_{MODEL_NAME}_{DATASET_NAME}",
                                       f"threshold_{threshold_type}_sparsity_{sparsity_goal}")
            os.makedirs(exp_dir, exist_ok=True)
            logger = Logger(exp_dir, filename=f"log.txt")
            logger.start()

            model = get_model(
                model_name=MODEL_NAME,
                num_classes=num_classes,
                pretrained=PRETRAINED
            )
#             pruning_start_time = time.time()
            if MASK_TRANSFER == False:
                # Re-compute the score
                print(f"Mask Transfer {MASK_TRANSFER}, Re-computing weight importance scores...")
                score_cache = compute_score(model, n_components=N_COMPONENTS, nfm_max_iter=NFM_MAX_ITER)
                

            # --- 3. Convert to Masked Model ---
            last_layer = get_last_linear_layer(model)
            print(f"Verify: Last linear Layer of {MODEL_NAME} is ", last_layer)
            model = convert_to_masked(model, last_layer)
            model = model.to(DEVICE)

            # --- 4. Find Optimal STD Factor and Apply Mask ---
            print(f"Finding optimal std_factor for {sparsity_goal}% sparsity...")
            if GLOBAL:
                opt_std_factor = find_optimal_std_factor_global(model, score_cache, sparsity_goal, threshold_type, std_factor_range=(opt_std_factor, 25.0))
            else:
                opt_std_factor = find_optimal_std_factor(model, score_cache, sparsity_goal, threshold_type, std_factor_range=(opt_std_factor, 25.0))
                                       
            if opt_std_factor is None:
                print("Could not find optimal std_factor. Skipping.")
                logger.stop()
                continue
                        
            print(f"Verify: optimal std_factor for {sparsity_goal}% sparsity : {opt_std_factor}")
            
            if GLOBAL:
                if CONSTRAINED:                                    
                    apply_nmf_masks_global_constrained(model, score_cache, threshold_type=threshold_type, std_factor=opt_std_factor)
                else:
                    apply_nmf_masks_global(model, score_cache, threshold_type=threshold_type, std_factor=opt_std_factor) 
            else:
                apply_nmf_masks(model, score_cache, threshold_type=threshold_type, std_factor=opt_std_factor)             

            pruning_end_time = time.time()
            pruning_time = pruning_end_time - pruning_start_time
            print("The pruning + MORT time is: \t", pruning_time)

            print("Initial pruning statistics:")
            count_zeros_in_model(model)
            # print_layer_pruning_statistics(model)
            # --- 7. Befor traing Statistics ---
            print("\nPre-Pruning Statistics:")
            print_pruning_statistics(model)
            print_layer_pruning_statistics(model)
            

            # --- 5. Train the Pruned Model ---
            optimizer = optim.SGD(model.parameters(), lr=LEARNING_RATE, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY, nesterov=False)
#             scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS)
            scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[30, 60, 80], gamma=0.1)

            best_acc = 0
            best_model_state_dict = None

            print("Starting training of the pruned model...")
            for epoch in range(EPOCHS):
                start_time = time.time()
                train_with_mask(model, train_loader, optimizer, scheduler, DEVICE)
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
                regular_model = get_model(
                    model_name=MODEL_NAME,
                    num_classes=num_classes,
                    pretrained=PRETRAINED
                )
                # regular_model = resnet18(num_classes=num_classes)
                copy_the_weights_to_regular_model(model, regular_model)
                save_path = os.path.join(exp_dir, f"{DATASET_NAME}_{MODEL_NAME}_s{sparsity_goal}_best.pth")
                torch.save(regular_model.state_dict(), save_path)
                print(f"Pruned model saved to {save_path}")
                
                print(f"Computing FLOPs of Pruned model")
                raw_flops = metrics.flop_regular(regular_model, INPUT_SHAPE, device=DEVICE)
                report = metrics.summary_sparse_flops(regular_model, raw_flops)
                
                total_raw_flops = report["raw_flops"].sum()
                total_eff_flops = report["effective_flops"].sum()

                # print Estimated Total Dense FLOPs
                print(f"Estimated Total Dense FLOPs: {int(total_raw_flops):,}")
                print(f"Estimated Total Pruned FLOPs: {int(total_eff_flops):,}")
                if total_raw_flops > 0:
                    flops_reduction_percentage = (1.0 - (total_eff_flops / total_raw_flops)) * 100
                    print(f"Estimated Total FLOPs Reduction: {flops_reduction_percentage:.2f}%")
                else:
                    print("No FLOPs calculated for total reduction.")

            # --- 7. Log Final Statistics ---
            print("\nFinal Pruning Statistics:")
            print_pruning_statistics(model)
            print_layer_pruning_statistics(model)

            logger.stop()
            print(f"--- Experiment Finished: Threshold={threshold_type}, Sparsity={sparsity_goal}% ---")

if __name__ == '__main__':
    main()
