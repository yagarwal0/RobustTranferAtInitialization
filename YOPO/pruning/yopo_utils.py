# pruning/yopo_utils.py

import torch
import torch.nn as nn
import numpy as np
from copy import deepcopy
import pickle

from . import nmf_utils
from .masked_blocks import MaskedLinear, MaskedConv2d

def compute_score(model, MODEL_NAME=None, n_components=7, nfm_max_iter=200):
    """
    Computes scores for convolutional and linear layers of a model,
    excluding the last classification layer, batch norm, shortcut, and biases.

    Args:
        model (torch.nn.Module): The input PyTorch model.
        n_components (int): The number of components for NMF.
        nfm_max_iter (int): The maximum number of iterations for NMF.

    Returns:
        dict: A dictionary containing computed scores and related statistics for each layer.
    """
    score_cache = {}
    last_layer_name = None

    # Find the name of the last linear layer (classification layer)
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            last_layer_name = name + '.weight' # Append .weight to get the parameter name

    for name, param in model.named_parameters():
        # Skip if not a weight parameter, or if it's a bias, batch norm, shortcut, or the last layer's weight
        if 'weight' in name and param.dim() > 1 and 'bn' not in name and 'shortcut' not in name and name != last_layer_name:
            print(f"Computing score for {name}...")
            W_shape = param.shape  # Store original shape
            # print(f"Shape {W_shape}...")
            # Flatten weights to 2D for NMF. Handle Conv2d and Linear layers.
            if param.dim() == 4: # Conv2d
                 W2D = param.data.cpu().numpy().reshape(W_shape[0], -1)
            elif param.dim() == 2: # Linear
                 W2D = param.data.cpu().numpy()


            W2D = np.abs(W2D) # NMF typically works on non-negative data, using absolute values

            # Apply NMF
            # Assuming nmf_utils.apply_nmf function exists and works with numpy arrays
            try:
                W, H = nmf_utils.apply_nmf(W2D, n_components=n_components, iter=nfm_max_iter)
                W_reconstructed = np.dot(W, H)
                # Delta Error Score
                score = abs(W2D - W_reconstructed)

                # Compute statistics
                median_score = np.median(score)

                score_cache[name] = {
                    'score': score,
                    'median': median_score,
                    'mad': np.median(np.abs(score - median_score)),
                    'mean': np.mean(score),
                    'std': np.std(score)
                }
            except Exception as e:
                print(f"Error applying NMF to {name}: {e}")
                # Optionally, store None or an error indicator in the cache
                score_cache[name] = {'error': str(e)}
    if MODEL_NAME != None:
        filename = f"./oo_score/{MODEL_NAME}_score.pkl"
        with open(filename, "wb") as f:
            pickle.dump(score_cache, f)
        print(f"Score cache saved as {filename}")

    return score_cache

def transfer_score(model, transfer_score_cache, n_components=7, nfm_max_iter=200):
    """
    Computes scores for convolutional and linear layers of a model,
    excluding those already present in the transfer_score_cache,
    the last classification layer, batch norm, shortcut, and biases.

    Args:
        model (torch.nn.Module): The input PyTorch model.
        transfer_score_cache (dict): A dictionary containing pre-computed scores.
        n_components (int): The number of components for NMF.
        nfm_max_iter (int): The maximum number of iterations for NMF.

    Returns:
        dict: A dictionary containing computed scores and related statistics for each layer,
              including those from the transfer_score_cache.
    """
    # Start with the scores from the transfer_score_cache
    score_cache = transfer_score_cache.copy()
    last_layer_name = None

    # Find the name of the last linear layer (classification layer)
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            last_layer_name = name + '.weight' # Append .weight to get the parameter name

    for name, param in model.named_parameters():
        # Skip if not a weight parameter, or if it's a bias, batch norm, shortcut, or the last layer's weight
        # Also, skip if the layer's score is already in the transfer_score_cache
        if 'weight' in name and param.dim() > 1 and 'bn' not in name and 'shortcut' not in name and name != last_layer_name and name not in transfer_score_cache:
            print(f"Computing transfer score for {name}...")
            W_shape = param.shape  # Store original shape
            # print(f"Shape {W_shape}...")
            # Flatten weights to 2D for NMF. Handle Conv2d and Linear layers.
            if param.dim() == 4: # Conv2d
                 W2D = param.data.cpu().numpy().reshape(W_shape[0], -1)
            elif param.dim() == 2: # Linear
                 W2D = param.data.cpu().numpy()


            W2D = np.abs(W2D) # NMF typically works on non-negative data, using absolute values

            # Apply NMF
            # Assuming nmf_utils.apply_nmf function exists and works with numpy arrays
            try:
                W, H = nmf_utils.apply_nmf(W2D, n_components=n_components, iter=nfm_max_iter)
                W_reconstructed = np.dot(W, H)
                # Delta Error Score
                score = abs(W2D - W_reconstructed)

                # Compute statistics
                median_score = np.median(score)

                score_cache[name] = {
                    'score': score,
                    'median': median_score,
                    'mad': np.median(np.abs(score - median_score)),
                    'mean': np.mean(score),
                    'std': np.std(score)
                }
            except Exception as e:
                print(f"Error applying NMF to {name}: {e}")
                # Optionally, store None or an error indicator in the cache
                score_cache[name] = {'error': str(e)}


    return score_cache

# Load the oo score
def get_oo_score(MODEL_NAME):
    filename = f"./oo_score/{MODEL_NAME}_score.pkl"
    with open(filename, "rb") as f:
        score_cache = pickle.load(f)
    print(f"Score cache loaded from {filename}")
    return score_cache


def mask_gradients(model):
    """
    Applies the mask to the gradients of masked layers.
    """
    for m in model.modules():
        if isinstance(m, (MaskedLinear, MaskedConv2d)):
            if m.weight.grad is not None:
                m.weight.grad *= m.mask

                
def apply_nmf_masks(model, score_cache, threshold_type, std_factor=1.0):
    """
    Applies pruning masks to the weights of convolutional and linear layers
    based on NMF scores. Skips the last classification layer, batch norm,
    shortcut, and biases.

    Args:
        model (torch.nn.Module): The input PyTorch model with Masked layers.
        score_cache (dict): A dictionary containing computed scores and statistics.
        threshold_type (str): Type of threshold to use ('std' or 'mad').
        std_factor (float): Factor to multiply with standard deviation or MAD for threshold calculation.
    """
    last_layer_name = None

    # Find the name of the last linear layer (classification layer)
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            last_layer_name = name + '.weight' # Append .weight to get the parameter name
            
            
    for name, param in model.named_parameters():
        # Apply mask only to the layers for which score was computed
        if name in score_cache and 'error' not in score_cache[name]:
            score_data = score_cache[name]
            score = score_data['score']

            if threshold_type == 'std':
                mean_score = score_data['mean']
                std_score = score_data['std']
                threshold = mean_score + std_factor * std_score
            elif threshold_type == 'mad':
              median_score = score_data['median']
              mad_score = score_data['mad']
              # Clip the threshold to be within the range of scores to avoid issues with very small MAD
              threshold = np.clip(median_score + std_factor * mad_score,
                                  np.min(score), np.max(score))
            else:
                print(f"Warning: Unknown threshold type '{threshold_type}'. Skipping masking for layer {name}.")
                continue

            # Create the mask based on the threshold
            # The mask should have the same shape as the original parameter data before flattening for NMF
            original_shape = param.shape
            mask_np = (score > threshold).astype(np.float32).reshape(original_shape)

            # Apply the mask using the set_mask method of the Masked module
            # Find the parent module of the parameter
            module_name = name.rsplit('.', 1)[0]
            param_module = dict(model.named_modules()).get(module_name)


            if hasattr(param_module, 'set_mask'):
                 # Move the mask to the same device as the parameter
                param_module.set_mask(torch.tensor(mask_np, device=param.device))
                # Apply the mask to the weights
                param_module.apply_mask()
                # print(f"Applied mask to {name}. Sparsity: {torch.sum(param_module.mask == 0) / param_module.mask.numel() * 100:.2f}%") # Debug info
            else:
                print(f"Warning: Module for parameter '{name}' does not have a 'set_mask' method. Skipping masking.")

                

def find_optimal_std_factor(model, score_cache, sparsity_goal, threshold_type, std_factor_range=(0.1, 3.0), num_steps=100):
    """
    Finds the optimal std_factor to achieve a sparsity goal using NMF-based pruning.

    Args:
        model (torch.nn.Module): The input PyTorch model (can be a Masked model).
        score_cache (dict): A dictionary containing computed scores and statistics.
        sparsity_goal (float): The target sparsity percentage (e.g., 90.0 for 90%).
        threshold_type (str): Type of threshold to use ('std' or 'mad').
        std_factor_range (tuple): The range of std_factor to search within.
        num_steps (int): The number of steps to evaluate within the std_factor_range.

    Returns:
        float: The optimal std_factor that results in the closest sparsity to the goal.
    """
    best_std_factor = None
    min_sparsity_diff = float('inf')

    std_factors_to_test = np.linspace(std_factor_range[0], std_factor_range[1], num_steps)

    print(f"Searching for optimal std_factor to achieve {sparsity_goal:.2f}% sparsity with threshold type '{threshold_type}'...")

    # Get total parameters for sparsity calculation before any masking
    total_learnable_params = 0
    for name, param in model.named_parameters():
         if 'weight' in name and param.requires_grad:
              total_learnable_params += param.numel()
    if total_learnable_params == 0:
        print("No learnable weight parameters found in the model.")
        return None


    for std_factor in std_factors_to_test:
        # Create a deep copy of the model to apply masks without affecting the original
        model_copy = deepcopy(model)

        # Apply NMF masks with the current std_factor
        # Ensure apply_nmf_masks function works with deepcopy or re-initializes masks if necessary
        # Assuming apply_nmf_masks correctly handles a model copy
        apply_nmf_masks(model_copy, score_cache, threshold_type, std_factor)

        # Calculate sparsity after applying the mask
        zero_params = 0
        for name, param in model_copy.named_parameters():
             if 'weight' in name and param.requires_grad:
                  zero_params += torch.sum(param == 0).item()

        current_sparsity = (zero_params / total_learnable_params) * 100 if total_learnable_params > 0 else 0
        sparsity_diff = abs(current_sparsity - sparsity_goal)

        # print(f"  Testing std_factor={std_factor:.4f}: Achieved sparsity={current_sparsity:.2f}% (Diff={sparsity_diff:.2f}%)")


        if sparsity_diff < min_sparsity_diff:
            min_sparsity_diff = sparsity_diff
            best_std_factor = std_factor

    print(f"Optimal std_factor found: {best_std_factor:.4f} (Achieved sparsity closest to {sparsity_goal:.2f}%)")
    return best_std_factor


def convert_to_masked(model, last_layer):
    """
    Recusive function to converts standard nn.Linear and nn.Conv2d layers to Masked versions.
    """
    for name, module in model.named_children():
        if isinstance(module, nn.Conv2d):
            masked = MaskedConv2d(module.in_channels, module.out_channels, module.kernel_size,
                                   stride=module.stride, padding=module.padding, dilation=module.dilation,
                                   groups=module.groups, bias=(module.bias is not None))
            masked.weight.data.copy_(module.weight.data)
            if module.bias is not None:
                masked.bias.data.copy_(module.bias.data)
            setattr(model, name, masked)

        elif isinstance(module, nn.Linear):
            # Skip converting the final classification layer
            if module == last_layer:
                continue
            masked = MaskedLinear(module.in_features, module.out_features, bias=(module.bias is not None))
            masked.weight.data.copy_(module.weight.data)
            if module.bias is not None:
                masked.bias.data.copy_(module.bias.data)
            setattr(model, name, masked)

        else:
            convert_to_masked(module, last_layer)  # recurse
    return model



def apply_nmf_masks_global(model, score_cache, threshold_type, std_factor=1.0):
    """
    Applies pruning masks to the weights of convolutional and linear layers
    based on a global NMF score threshold. Skips the last classification layer,
    batch norm, shortcut, and biases.

    Args:
        model (torch.nn.Module): The input PyTorch model with Masked layers.
        score_cache (dict): A dictionary containing computed scores and statistics for each layer.
        threshold_type (str): Type of threshold to use ('std' or 'mad').
        std_factor (float): Factor to multiply with global standard deviation or MAD for threshold calculation.
    """

    all_scores = []
    for name, score_data in score_cache.items():
        if 'score' in score_data and 'error' not in score_data:
            all_scores.append(score_data['score'].flatten())

    if not all_scores:
        print("No valid score data found in score_cache. Cannot compute global threshold.")
        return

    # Concatenate all scores to compute global statistics
    global_scores = np.concatenate(all_scores)

    if threshold_type == 'std':
        global_mean_score = np.mean(global_scores)
        global_std_score = np.std(global_scores)
        global_threshold = global_mean_score + std_factor * global_std_score
    elif threshold_type == 'mad':
        global_median_score = np.median(global_scores)
        global_mad_score = np.median(np.abs(global_scores - global_median_score))
        # Clip the threshold to be within the range of global scores
        global_threshold = np.clip(global_median_score + std_factor * global_mad_score,
                                   np.min(global_scores), np.max(global_scores))
    else:
        print(f"Warning: Unknown threshold type '{threshold_type}'. Skipping global masking.")
        return

    print(f"Global threshold ({threshold_type}, std_factor={std_factor:.2f}): {global_threshold:.6f}")


    last_layer_name = None
    # Find the name of the last linear layer (classification layer)
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            last_layer_name = name + '.weight' # Append .weight to get the parameter name


    for name, param in model.named_parameters():
        # Apply mask only to the layers for which score was computed and skip the last layer
        if name in score_cache and 'error' not in score_cache[name] and name != last_layer_name:
            score_data = score_cache[name]
            score = score_data['score']

            # Create the mask based on the global threshold
            # The mask should have the same shape as the original parameter data before flattening for NMF
            original_shape = param.shape
            mask_np = (score > global_threshold).astype(np.float32).reshape(original_shape)

            # Apply the mask using the set_mask method of the Masked module
            # Find the parent module of the parameter
            module_name = name.rsplit('.', 1)[0]
            param_module = dict(model.named_modules()).get(module_name)


            if hasattr(param_module, 'set_mask'):
                 # Move the mask to the same device as the parameter
                param_module.set_mask(torch.tensor(mask_np, device=param.device))
                # Apply the mask to the weights
                param_module.apply_mask()
                # print(f"Applied mask to {name}. Sparsity: {torch.sum(param_module.mask == 0) / param_module.mask.numel() * 100:.2f}%") # Debug info
            else:
                print(f"Warning: Module for parameter '{name}' does not have a 'set_mask' method. Skipping masking.")
                
                
def find_optimal_std_factor_global(model, score_cache, sparsity_goal, threshold_type="mad", std_factor_range=(0.1, 3.0), num_steps=100):
    """
    Finds the optimal std_factor to achieve a sparsity goal using NMF-based pruning.

    Args:
        model (torch.nn.Module): The input PyTorch model (can be a Masked model).
        score_cache (dict): A dictionary containing computed scores and statistics.
        sparsity_goal (float): The target sparsity percentage (e.g., 90.0 for 90%).
        sparsity_type_global (bool): If True, use global sparsity calculation, otherwise layer-wise.
        threshold_type (str): Type of threshold to use ('std' or 'mad').
        std_factor_range (tuple): The range of std_factor to search within.
        num_steps (int): The number of steps to evaluate within the std_factor_range.

    Returns:
        float: The optimal std_factor that results in the closest sparsity to the goal.
    """
    best_std_factor = None
    min_sparsity_diff = float('inf')

    std_factors_to_test = np.linspace(std_factor_range[0], std_factor_range[1], num_steps)

    print(f"Searching for optimal std_factor to achieve {sparsity_goal:.2f}% sparsity with threshold type '{threshold_type}'...")

    # Get total parameters for sparsity calculation before any masking
    total_learnable_params = 0
    for name, param in model.named_parameters():
         if 'weight' in name and param.requires_grad:
              total_learnable_params += param.numel()
    if total_learnable_params == 0:
        print("No learnable weight parameters found in the model.")
        return None


    for std_factor in std_factors_to_test:
        # Create a deep copy of the model to apply masks without affecting the original
        model_copy = deepcopy(model)

        # Apply NMF masks with the current std_factor
        # Ensure apply_nmf_masks function works with deepcopy or re-initializes masks if necessary
        # Assuming apply_nmf_masks correctly handles a model copy

        apply_nmf_masks_global(model_copy, score_cache, threshold_type, std_factor)

        # Calculate sparsity after applying the mask
        zero_params = 0
        for name, param in model_copy.named_parameters():
             if 'weight' in name and param.requires_grad:
                  zero_params += torch.sum(param == 0).item()

        current_sparsity = (zero_params / total_learnable_params) * 100 if total_learnable_params > 0 else 0
        sparsity_diff = abs(current_sparsity - sparsity_goal)

        print(f"  Testing std_factor={std_factor:.4f}: Achieved sparsity={current_sparsity:.2f}% (Diff={sparsity_diff:.2f}%)")


        if sparsity_diff < min_sparsity_diff:
            min_sparsity_diff = sparsity_diff
            best_std_factor = std_factor
        else:
            break

    print(f"Optimal std_factor found: {best_std_factor:.4f} (Achieved sparsity closest to {sparsity_goal:.2f}%)")
    # round
    best_std_factor = round(best_std_factor, 2)
    return best_std_factor



def apply_nmf_masks_global_constrained(model, score_cache, threshold_type, std_factor=1.0, m_min=20, c_min=0):
    """
    Applies pruning masks to the weights of convolutional and linear layers
    based on a global NMF score threshold, with constraints on minimum
    per-row and per-column mask elements to prevent layer collapse.

    Args:
        model (torch.nn.Module): The input PyTorch model with Masked layers.
        score_cache (dict): A dictionary containing computed scores and statistics for each layer.
        global_scores (np.ndarray): Flattened array of all scores to compute global statistics.
        threshold_type (str): Type of threshold to use ('std' or 'mad').
        std_factor (float): Factor to multiply with global standard deviation or MAD for threshold calculation.
        m_min (int): Minimum number of elements to keep per row (output channel/feature).
        c_min (int): Minimum number of elements to keep per column (input channel/feature).
    """

    if not all(name in score_cache and 'score' in score_cache[name] and 'error' not in score_cache[name] for name in score_cache):
        print("Score cache is incomplete or contains errors. Cannot apply constrained global masking.")
        return

    all_scores = []
    for name, score_data in score_cache.items():
        if 'score' in score_data and 'error' not in score_data:
            all_scores.append(score_data['score'].flatten())

    if not all_scores:
        print("No valid score data found in score_cache. Cannot compute global threshold.")
        return

    # Concatenate all scores to compute global statistics
    global_scores = np.concatenate(all_scores)

    if threshold_type == 'std':
        global_mean_score = np.mean(global_scores)
        global_std_score = np.std(global_scores)
        global_threshold = global_mean_score + std_factor * global_std_score
    elif threshold_type == 'mad':
        global_median_score = np.median(global_scores)
        global_mad_score = np.median(np.abs(global_scores - global_median_score))
        # Clip the threshold to be within the range of global scores
        global_threshold = np.clip(global_median_score + std_factor * global_mad_score,
                                   np.min(global_scores), np.max(global_scores))
    else:
        print(f"Warning: Unknown threshold type '{threshold_type}'. Skipping global masking.")
        return

    print(f"Global threshold ({threshold_type}, std_factor={std_factor:.2f}): {global_threshold:.6f}")

    last_layer_name = None
    # Find the name of the last linear layer (classification layer)
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            last_layer_name = name + '.weight' # Append .weight to get the parameter name

    for name, param in model.named_parameters():
        # Apply mask only to the layers for which score was computed and skip the last layer
        if 'weight' in name and param.requires_grad and name in score_cache and 'error' not in score_cache[name] and name != last_layer_name:
            score_data = score_cache[name]
            score = score_data['score'] # This is already reshaped to original shape if needed in compute_score

            # Create the initial mask based on the global threshold
            original_shape = param.shape
            mask_np = (score > global_threshold).astype(np.float32)


            # --- Enforce constraints ---

            # Enforce minimum per-row elements (output channels/features)
            # For Conv2d: shape is (out_channels, in_channels, kernel_h, kernel_w)
            # For Linear: shape is (out_features, in_features)
            if mask_np.ndim > 1: # Apply constraints only to layers with at least 2 dimensions
                row_sums = np.sum(mask_np, axis=tuple(range(1, mask_np.ndim)))
                rows_to_fix = np.where(row_sums < m_min)[0]

                if len(rows_to_fix) > 0:
                    # For each row that needs fixing, find the elements with the highest scores
                    # and set them to 1 until m_min is reached.
                    for row_idx in rows_to_fix:
                        # Flatten the scores for this row
                        row_score_flat = score[row_idx].flatten()
                        # Get the indices of elements sorted by score in descending order
                        sorted_indices_flat = np.argsort(row_score_flat)[::-1]
                        # Get the current number of non-zero elements in this row's mask
                        current_row_ones = np.sum(mask_np[row_idx])
                        # Calculate how many more elements are needed
                        needed_ones = m_min - current_row_ones

                        if needed_ones > 0:
                            # Select the top 'needed_ones' indices
                            indices_to_set_one_flat = sorted_indices_flat[:int(needed_ones)]
                            # Convert flat indices back to original shape indices for the row
                            original_indices = np.unravel_index(indices_to_set_one_flat, score[row_idx].shape)
                            # Set the corresponding mask elements to 1
                            mask_np[row_idx][original_indices] = 1.0


            # Enforce minimum per-column elements (input channels/features for Conv2d)
            if mask_np.ndim == 4 and c_min > 0: # Only for Conv2d layers and if c_min > 0
                # Sum over output channels, kernel height, and kernel width
                col_sums = np.sum(mask_np, axis=(0, 2, 3))
                cols_to_fix = np.where(col_sums < c_min)[0]

                if len(cols_to_fix) > 0:
                    # For each column that needs fixing, find the elements with the highest scores
                    # and set them to 1 until c_min is reached.
                    for col_idx in cols_to_fix:
                        # Get the scores for this input channel across all output channels and kernel
                        col_scores = score[:, col_idx, :, :]
                        # Flatten the scores for this column
                        col_score_flat = col_scores.flatten()
                        # Get the indices of elements sorted by score in descending order
                        sorted_indices_flat = np.argsort(col_score_flat)[::-1]
                         # Get the current number of non-zero elements in this column's mask
                        current_col_ones = np.sum(mask_np[:, col_idx, :, :])
                        # Calculate how many more elements are needed
                        needed_ones = c_min - current_col_ones

                        if needed_ones > 0:
                            # Select the top 'needed_ones' indices
                            indices_to_set_one_in_col_flat = sorted_indices_flat[:int(needed_ones)]
                            # Get the corresponding global flat indices
                            # This part was potentially problematic. Let's rethink index mapping.
                            # Instead of re-flattening and finding global indices, let's work with the original shape indices directly.

                            # Get the original indices corresponding to the flattened scores in this column
                            original_indices_in_col = np.unravel_index(np.arange(col_scores.size).flatten(), col_scores.shape)

                            # Sort these original indices based on the flattened scores in this column
                            sorted_original_indices_in_col = tuple(idx[sorted_indices_flat] for idx in original_indices_in_col)

                            # Select the top 'needed_ones' original indices
                            indices_to_set_one_original = tuple(idx[:int(needed_ones)] for idx in sorted_original_indices_in_col)

                            # Map these relative indices within the column back to the global mask_np indices
                            # The row indices are already correct (indices_to_set_one_original[0])
                            # The column index is fixed (col_idx)
                            # The kernel indices are also correct (indices_to_set_one_original[1], indices_to_set_one_original[2])
                            global_mask_indices = (indices_to_set_one_original[0],
                                                   np.full_like(indices_to_set_one_original[0], col_idx),
                                                   indices_to_set_one_original[1],
                                                   indices_to_set_one_original[2])

                            # Set the corresponding mask elements to 1
                            mask_np[global_mask_indices] = 1.0



            # Apply the mask using the set_mask method of the Masked module
            module_name = name.rsplit('.', 1)[0]
            param_module = dict(model.named_modules()).get(module_name)
            # The mask should have the same shape as the original parameter data before flattening for NMF
            mask_np = mask_np.reshape(original_shape)

            if hasattr(param_module, 'set_mask'):
                 # Move the mask to the same device as the parameter
                mask_tensor = torch.tensor(mask_np, device=param.device)
                # print(f"Layer: {name}, Weight shape: {param.shape}, Mask shape: {mask_tensor.shape}") # Debug print
                param_module.set_mask(mask_tensor)
                # Apply the mask to the weights
                param_module.apply_mask()
            else:
                print(f"Warning: Module for parameter '{name}' does not have a 'set_mask' method. Skipping masking.")
