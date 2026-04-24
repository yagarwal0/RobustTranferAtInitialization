import torch
import torch.nn as nn
import torchvision.models as models
import warnings

# --- Assumed Custom Model Imports ---
# These files and classes/functions must exist in your project structure for
# the custom models to work. We wrap them in try-except blocks to allow this
# helper file to be run standalone for testing standard models.
try:
    from models.wideresnet import WideResNet
    from models.resnet_cifar import resnet20, resnet32, resnet56, resnet110
except ImportError:
    warnings.warn("Could not import custom models (WideResNet, resnet_cifar). "
                  "Only standard torchvision models will be available.")

def get_model(model_name, num_classes, pretrained=False):
    """
    Returns a model instance based on its name.

    This function acts as a factory for creating models. It supports:
    1. Standard torchvision models (e.g., 'resnet18', 'vgg19', 'wide_resnet50_2').
    2. Custom models defined in the `models` directory (e.g., 'wideresnet-28-10', 'resnet32').

    It also handles adapting the model's final classification layer to match the
    number of classes in the target dataset.

    Args:
        model_name (str): The name of the model architecture.
        num_classes (int): The number of output classes for the final layer.
        pretrained (bool): If True, load weights pre-trained on ImageNet.

    Returns:
        torch.nn.Module: An instance of the requested model.
        
    Raises:
        ValueError: If the model_name is not recognized.
    """
    model_name = model_name.lower()
    print(f"Loading model: '{model_name}' | Pre-trained: {pretrained} | Classes: {num_classes}")

    # --- 1. Handle Custom Models First ---

    # Example: Custom WideResNet-28-10
    if model_name == 'wideresnet-28-10':
        if pretrained:
            warnings.warn(f"Custom model '{model_name}' does not support 'pretrained=True'.")
        # This assumes your WideResNet class has a specific signature.
        return WideResNet(depth=28, widen_factor=10, num_classes=num_classes)

    # CIFAR-style ResNets (ResNet32, ResNet56, etc.)
    elif model_name in ['resnet20', 'resnet32', 'resnet56', 'resnet110']:
        if pretrained:
            warnings.warn(f"CIFAR-style ResNet '{model_name}' does not support 'pretrained=True'.")
        try:
            # Dynamically gets the function (resnet32, resnet56) from the imported module
            model_fn = globals()[model_name]
            return model_fn(num_classes=num_classes)
        except KeyError:
            raise ImportError(f"Custom model function '{model_name}' was not found. "
                              "Ensure it is imported correctly in model_helper.py from models/resnet_cifar.py.")

    # --- 2. Handle Standard Torchvision Models ---
    
    # Check if the model exists in torchvision.models
    if hasattr(models, model_name):
        model = getattr(models, model_name)(pretrained=pretrained)

        # Adapt the final layer for the new number of classes
        if 'resnet' in model_name or 'resnext' in model_name or 'inception' in model_name or 'wide_resnet' in model_name:
            num_ftrs = model.fc.in_features
            model.fc = nn.Linear(num_ftrs, num_classes)
        
        elif 'vgg' in model_name or 'alexnet' in model_name:
            num_ftrs = model.classifier[-1].in_features
            model.classifier[-1] = nn.Linear(num_ftrs, num_classes)
            
        elif 'densenet' in model_name:
            num_ftrs = model.classifier.in_features
            model.classifier = nn.Linear(num_ftrs, num_classes)
            
        elif 'mobilenet' in model_name:
            num_ftrs = model.classifier[-1].in_features
            model.classifier[-1] = nn.Linear(num_ftrs, num_classes)

        else:
            raise ValueError(f"Final layer adaptation for torchvision model '{model_name}' is not implemented. Please add it.")
            
        return model
    
    # --- 3. Handle Failure ---
    else:
        raise ValueError(f"Model name '{model_name}' is not recognized.")


if __name__ == '__main__':
    # This block demonstrates how to use the function and verifies it works.
    # We create dummy custom models here to make this file runnable on its own.

    # --- Create dummy custom models for testing purposes ---
    def resnet32(num_classes):
        print(f"-> Called DUMMY resnet32 function with {num_classes} classes.")
        return nn.Sequential(nn.Conv2d(3, 16, 3, 1, 1), nn.ReLU(), nn.Linear(16, num_classes))

    def resnet56(num_classes):
        print(f"-> Called DUMMY resnet56 function with {num_classes} classes.")
        return nn.Sequential(nn.Conv2d(3, 16, 3, 1, 1), nn.ReLU(), nn.Linear(16, num_classes))
    
    class WideResNet:
        def __init__(self, depth, widen_factor, num_classes):
            print(f"-> Initialized DUMMY WideResNet with depth={depth}, widen_factor={widen_factor}, classes={num_classes}.")
        def __call__(self, x): # Dummy forward pass
            return torch.randn(x.shape[0], num_classes)
            
    # --- Test Cases ---
    
#     print("\n--- Testing with torchvision ResNet-18 ---")
#     model_resnet = get_model('resnet18', num_classes=200, pretrained=True)
#     print("Final layer:", model_resnet.fc)
#     assert model_resnet.fc.out_features == 200
#     print("-" * 40)

#     print("\n--- Testing with torchvision VGG-19 ---")
#     model_vgg = get_model('vgg19', num_classes=101, pretrained=True)
#     print("Final layer:", model_vgg.classifier[-1])
#     assert model_vgg.classifier[-1].out_features == 101
#     print("-" * 40)
    
#     print("\n--- Testing with torchvision WideResNet-50-2 ---")
#     model_wrn_tv = get_model('wide_resnet50_2', num_classes=10, pretrained=False)
#     print("Final layer:", model_wrn_tv.fc)
#     assert model_wrn_tv.fc.out_features == 10
#     print("-" * 40)
    
    # --- Testing Custom Models (using our dummies) ---
    print("\n--- Testing with custom ResNet-32 (CIFAR-style) ---")
    # To test custom models, we need to make our dummy functions available globally
    globals()['resnet32'] = resnet32
    model_res32 = get_model('resnet32', num_classes=10, pretrained=False)
    print(model_res32)
    print("Model loaded successfully.")
    print("-" * 40)
    
    print("\n--- Testing with custom ResNet-56 (CIFAR-style) ---")
    globals()['resnet56'] = resnet56
    model_res56 = get_model('resnet56', num_classes=100, pretrained=False)
    print("Model loaded successfully.")
    print("-" * 40)
    
    print("\n--- Testing with custom WideResNet-28-10 ---")
    globals()['WideResNet'] = WideResNet
    model_wrn = get_model('wideresnet-28-10', num_classes=100, pretrained=False)
    print("Model loaded successfully.")
