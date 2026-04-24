# utils/helpers.py

import torch
import torch.nn as nn
import random
import numpy as np
from copy import deepcopy

def set_seed(seed):
    """
    Sets the random seed for reproducibility.
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def count_zeros_in_model(model):
    """
    Counts the number and percentage of zero-valued weights in a model.
    """
    total_params = 0
    zero_params = 0
    for name, param in model.named_parameters():
        if 'weight' in name:
            total_params += param.numel()
            zero_params += torch.sum(param == 0).item()
    zero_percentage = (zero_params / total_params) * 100 if total_params > 0 else 0
    print(f"Total parameters: {total_params}")
    print(f"Zero parameters: {zero_params}")
    print(f"Percentage of zeros: {zero_percentage:.2f}%")
    return zero_percentage

def get_last_linear_layer(model):
    """
    Find and retune the last linear layer of a model
    """
    last_linear_layer = None
    for module in model.modules():
        if isinstance(module, nn.Linear):
            last_linear_layer = module
    return last_linear_layer

def copy_the_weights_to_regular_model(model, regular_model):
    """
    function to copy the weights from mask model to regular, (befor saving the regular model)
    Iterate through the parameters of the masked model and copy the weights
    """
    # Create a copy of the masked model
    model_copy = deepcopy(model)

    # Ensure the architecture matches the original model
#     if model.__class__ != regular_model.__class__:
    
#       raise ValueError("Model architectures do not match.")

    # Create a state dictionary for the regular model
    regular_state_dict = regular_model.state_dict()

    # Iterate through the parameters of the masked model and copy the weights
    # applying the mask, and also copy bias and batch norm stats
    for name, param in model_copy.named_parameters():
        if param.requires_grad:
            # Handle weights
            if 'weight' in name:
                module_name = name.rsplit('.', 1)[0]
                masked_module = dict(model_copy.named_modules()).get(module_name)

                if hasattr(masked_module, 'mask'):
                    # Apply the mask to the weights before copying
                    masked_weights = param.data * masked_module.mask.to(param.device)
                    if name in regular_state_dict:
                        regular_state_dict[name].copy_(masked_weights)
                    else:
                        print(f"Warning: Parameter '{name}' not found in regular model's state_dict. Skipping.")

                elif name in regular_state_dict:
                    # If the layer is not masked (e.g., last linear layer), just copy the weights
                    regular_state_dict[name].copy_(param.data)
                else:
                    print(f"Warning: Parameter '{name}' not found in regular model's state_dict. Skipping.")

            # Handle biases
            elif 'bias' in name:
                if name in regular_state_dict:
                    regular_state_dict[name].copy_(param.data)
                else:
                    print(f"Warning: Parameter '{name}' not found in regular model's state_dict. Skipping bias.")

    # Copy Batch Normalization running stats (running_mean and running_var) and also weight and bias if they exist
    for name, module in model_copy.named_modules():
        if isinstance(module, nn.BatchNorm2d):
            if f'{name}.running_mean' in regular_state_dict:
                regular_state_dict[f'{name}.running_mean'].copy_(module.running_mean)
            else:
                print(f"Warning: Batch Norm running_mean '{name}.running_mean' not found in regular model's state_dict. Skipping.")

            if f'{name}.running_var' in regular_state_dict:
                regular_state_dict[f'{name}.running_var'].copy_(module.running_var)
            else:
                print(f"Warning: Batch Norm running_var '{name}.running_var' not found in regular model's state_dict. Skipping.")

            if f'{name}.weight' in regular_state_dict and module.weight is not None:
                regular_state_dict[f'{name}.weight'].copy_(module.weight.data)
            elif f'{name}.weight' in regular_state_dict and module.weight is None:
                pass # Regular model has weight but source does not
            elif f'{name}.weight' not in regular_state_dict and module.weight is not None:
                print(f"Warning: Batch Norm weight '{name}.weight' found in masked model but not in regular model's state_dict. Skipping.")


            if f'{name}.bias' in regular_state_dict and module.bias is not None:
                regular_state_dict[f'{name}.bias'].copy_(module.bias.data)
            elif f'{name}.bias' in regular_state_dict and module.bias is None:
                pass # Regular model has bias but source does not
            elif f'{name}.bias' not in regular_state_dict and module.bias is not None:
                print(f"Warning: Batch Norm bias '{name}.bias' found in masked model but not in regular model's state_dict. Skipping.")


    # Load the modified state dictionary into the regular model
    regular_model.load_state_dict(regular_state_dict)
    
    
def print_pruning_statistics(model):
    """
    Prints detailed pruning statistics for a PyTorch model.

    Args:
        model (torch.nn.Module): The pruned PyTorch model.
    """
    total_params = 0
    zero_params = 0
    zero_layers_count = 0
    zero_channels_count = 0
    total_channels = 0
    zero_kernels_count = 0
    total_kernels = 0

    print("\n--- Pruning Statistics ---")

    for name, param in model.named_parameters():
        if 'weight' in name and param.requires_grad:
            layer_total_params = param.numel()
            layer_zero_params = torch.sum(param == 0).item()

            total_params += layer_total_params
            zero_params += layer_zero_params

            # Check for completely zeroed layers (As we maintain modular sparsity == global sparsity)
            # Layer Collaped
            if layer_zero_params == layer_total_params and layer_total_params > 0:
                zero_layers_count += 1
                print(f"  Layer '{name}' is completely zeroed.")

            # Check for zeroed channels (for Conv2d and Linear layers)
            if param.dim() == 4: # Conv2d
                out_channels = param.shape[0]
                total_channels += out_channels
                # Check if an output channel is all zeros across input channels and kernel
                zero_out_channels = torch.sum(torch.sum(torch.sum(param == 0, dim=3), dim=2), dim=1) == (param.shape[1] * param.shape[2] * param.shape[3])
                zero_channels_count += torch.sum(zero_out_channels).item()
                if torch.sum(zero_out_channels).item() > 0:
                     print(f"  Layer '{name}': {torch.sum(zero_out_channels).item()} out of {out_channels} output channels are zeroed.")

                # Check for zeroed kernels
                # A kernel is zeroed if all its weights are zero
                num_kernels = param.shape[0] * param.shape[1] # out_channels * in_channels
                total_kernels += num_kernels
                # Reshape to (out_channels * in_channels, kernel_size_h, kernel_size_w)
                kernels = param.view(-1, param.shape[2], param.shape[3])
                zero_kernels = torch.sum(torch.sum(kernels == 0, dim=2), dim=1) == (param.shape[2] * param.shape[3])
                zero_kernels_count += torch.sum(zero_kernels).item()
                if torch.sum(zero_kernels).item() > 0:
                     print(f"  Layer '{name}': {torch.sum(zero_kernels).item()} out of {num_kernels} kernels are zeroed.")


            elif param.dim() == 2: # Linear
                out_features = param.shape[0]
                total_channels += out_features # Consider output features as channels
                 # Check if an output feature (neuron) is all zeros across input features
                zero_out_features = torch.sum(param == 0, dim=1) == param.shape[1]
                zero_channels_count += torch.sum(zero_out_features).item()
                if torch.sum(zero_out_features).item() > 0:
                     print(f"  Layer '{name}': {torch.sum(zero_out_features).item()} out of {out_features} output features (channels) are zeroed.")


    zero_percentage = (zero_params / total_params) * 100 if total_params > 0 else 0
    zero_channel_percentage = (zero_channels_count / total_channels) * 100 if total_channels > 0 else 0
    zero_kernel_percentage = (zero_kernels_count / total_kernels) * 100 if total_kernels > 0 else 0


    print(f"\nTotal learnable parameters: {total_params}")
    print(f"Zeroed parameters: {zero_params} ({zero_percentage:.2f}%)")
    print(f"Layer Collaped - Completely zeroed layers: {zero_layers_count}")
    print(f"Zeroed output channels/features: {zero_channels_count} ({zero_channel_percentage:.2f}%)")
    print(f"Zeroed kernels (in Conv2d layers): {zero_kernels_count} ({zero_kernel_percentage:.2f}%)")
    print("-------------------------")
    
    
def print_layer_pruning_statistics(model):
    """
    Prints layer-wise pruning statistics for a PyTorch model.

    Args:
        model (torch.nn.Module): The pruned PyTorch model.
    """
    print("\n--- Layer-wise Pruning Statistics ---")

    for name, param in model.named_parameters():
        if 'weight' in name and param.requires_grad:
            layer_total_params = param.numel()
            layer_zero_params = torch.sum(param == 0).item()
            layer_zero_percentage = (layer_zero_params / layer_total_params) * 100 if layer_total_params > 0 else 0

            print(f"Layer '{name}':")
            print(f"  Total parameters: {layer_total_params}")
            print(f"  Zeroed parameters: {layer_zero_params} ({layer_zero_percentage:.2f}%)")

    print("---------------------------------------")