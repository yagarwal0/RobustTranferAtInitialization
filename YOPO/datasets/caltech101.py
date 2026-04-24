import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset, random_split
import os

def get_caltech101_loaders(batch_size, data_dir='./data', train_split_ratio=0.8, num_workers=4):
    """
    Prepares and returns train and test DataLoaders for the Caltech 101 dataset.

    The Caltech 101 dataset from torchvision does not have a predefined train/test split,
    so this function handles the following steps:
    1. Downloads the dataset.
    2. Splits the dataset into training and testing sets based on the specified ratio.
    3. Applies appropriate data augmentation and normalization for VGG-style models.
    4. Creates and returns DataLoader objects for both sets.

    Args:
        batch_size (int): The number of samples per batch.
        data_dir (str, optional): The directory to save the dataset. Defaults to './data'.
        train_split_ratio (float, optional): The proportion of the dataset to use for training. 
                                             Defaults to 0.8 (80% train, 20% test).
        num_workers (int, optional): The number of subprocesses to use for data loading. 
                                     Defaults to 4.

    Returns:
        tuple: A tuple containing (train_loader, test_loader).
        int: The number of classes in the dataset.
    """
    
    # --- 1. Define Image Transformations ---
    # VGG models were trained on ImageNet. We use the same normalization statistics
    # and image size (224x224) to leverage the pre-trained weights effectively.
    
    # Normalization parameters for ImageNet
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])

    # Data augmentation and normalization for training
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize,
    ])

    # Just normalization and resizing for testing (no data augmentation)
    test_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        normalize,
    ])

    # --- 2. Download and Split the Dataset ---
    # We must apply different transforms to the train and test sets. A standard
    # random_split creates Subsets that point to the original dataset, which can
    # only have one transform.
    # The correct way is to create two separate dataset instances with different
    # transforms and then use the same random indices to create the subsets.

    # First, download the data if it doesn't exist
    base_dataset = datasets.Caltech101(root=data_dir, download=True)
    num_classes = len(base_dataset.categories)

    # Calculate the number of samples for train and test sets
    total_size = len(base_dataset)
    train_size = int(train_split_ratio * total_size)
    test_size = total_size - train_size

    # Ensure the directory exists
    os.makedirs(data_dir, exist_ok=True)
    
    # Create two instances of the dataset with their respective transforms
    train_dataset_instance = datasets.Caltech101(root=data_dir, transform=train_transform)
    test_dataset_instance = datasets.Caltech101(root=data_dir, transform=test_transform)

    # Use torch.utils.data.random_split to get the indices. We use a fixed generator
    # for reproducibility, ensuring the split is the same every time the code is run.
    train_subset, test_subset = random_split(base_dataset, [train_size, test_size],
                                             generator=torch.Generator().manual_seed(42))

    # Now, apply these indices to our transformed dataset instances
    train_dataset = Subset(train_dataset_instance, train_subset.indices)
    test_dataset = Subset(test_dataset_instance, test_subset.indices)
    
    print(f"Dataset split: {len(train_dataset)} training samples and {len(test_dataset)} testing samples.")
    print(f"Number of classes: {num_classes}")

    # --- 3. Create DataLoaders ---
    # pin_memory=True helps in speeding up data transfer from CPU to GPU.
    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=batch_size,
        shuffle=True,  # Shuffle training data to improve model generalization
        num_workers=num_workers,
        pin_memory=True
    )

    test_loader = DataLoader(
        dataset=test_dataset,
        batch_size=batch_size,
        shuffle=False, # No need to shuffle test data
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, test_loader, num_classes

if __name__ == '__main__':
    # This block demonstrates how to use the function and verifies the output.
    # It will only run when you execute `python caltech101.py` directly.
    
    BATCH_SIZE = 64
    DATA_DIR = './data_caltech101'

    print(f"--- Loading Caltech 101 Dataset ---")
    train_loader, test_loader, num_classes = get_caltech101_loaders(
        batch_size=BATCH_SIZE, 
        data_dir=DATA_DIR
    )

    print("\n--- Verifying DataLoaders ---")
    print(f"Number of training batches: {len(train_loader)}")
    print(f"Number of testing batches: {len(test_loader)}")
    print(f"Number of classes detected: {num_classes}")

    # Get one batch of training data
    try:
        images, labels = next(iter(train_loader))
        print("\n--- Verifying Batch Shapes ---")
        print(f"Shape of a batch of images: {images.shape}")
        print(f"  - Batch size: {images.shape[0]}")
        print(f"  - Channels: {images.shape[1]} (3 for RGB)")
        print(f"  - Image size: {images.shape[2]}x{images.shape[3]}")
        print(f"Shape of a batch of labels: {labels.shape}")
    except StopIteration:
        print("\nCould not retrieve a batch. Check if the dataset is empty or batch size is too large.")