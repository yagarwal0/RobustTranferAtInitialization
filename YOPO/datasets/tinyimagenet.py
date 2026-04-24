import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Dataset
import os
from PIL import Image

class TinyImageNetValDataset(Dataset):
    """
    Custom Dataset class for the Tiny ImageNet validation set.
    The validation set has a flat directory structure and labels are provided in a text file.
    """
    def __init__(self, val_dir, class_to_idx, transform=None):
        """
        Args:
            val_dir (str): Directory path to the validation folder (e.g., '.../val').
            class_to_idx (dict): A mapping from class name strings (e.g., 'n01443537') to integer labels.
                                 This must be consistent with the training set's mapping.
            transform (callable, optional): Optional transform to be applied on a sample.
        """
        self.val_dir = val_dir
        self.transform = transform
        self.class_to_idx = class_to_idx
        self.image_dir = os.path.join(val_dir, 'images')
        self.annotations_path = os.path.join(val_dir, 'val_annotations.txt')
        
        self.samples = self._load_samples()

    def _load_samples(self):
        samples = []
        with open(self.annotations_path, 'r') as f:
            for line in f:
                parts = line.strip().split('\t')
                img_name, class_id = parts[0], parts[1]
                img_path = os.path.join(self.image_dir, img_name)
                # Use the class_to_idx mapping to get the integer label
                label = self.class_to_idx[class_id]
                samples.append((img_path, label))
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        # Open image and ensure it's in RGB format
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
            
        return image, label

def get_tinyimagenet_loaders(batch_size, data_dir='./tiny-imagenet-200', num_workers=4, transform_type = "default"):
    """
    Prepares and returns train and test DataLoaders for the Tiny ImageNet dataset.

    NOTE: This function assumes you have already downloaded and unzipped the
    Tiny ImageNet dataset into the `data_dir`. The expected structure is:
    data_dir/
    ├── train/
    │   ├── n01443537/
    │   └── ... (199 more class folders)
    ├── val/
    │   ├── images/
    │   └── val_annotations.txt
    └── ...

    You can download the dataset from: http://cs231n.stanford.edu/tiny-imagenet-200.zip

    Args:
        batch_size (int): The number of samples per batch.
        data_dir (str, optional): The root directory of the Tiny ImageNet dataset.
        num_workers (int, optional): Number of subprocesses for data loading.
        transforms_type (str, optional): Type of transform need to be applied, cifar-style or imagenet-style (default) or tiny-imagenet style  

    Returns:
        tuple: A tuple containing (train_loader, test_loader).
        int: The number of classes in the dataset.
    """
    
    # --- 1. Check if the data directory exists ---
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(
            f"Tiny ImageNet directory not found at '{data_dir}'.\n"
            "Please download and unzip the dataset from http://cs231n.stanford.edu/tiny-imagenet-200.zip"
        )
        
    train_dir = os.path.join(data_dir, 'train')
    val_dir = os.path.join(data_dir, 'val')
    
    # --- 2. Define Image Transformations ---
    # ResNet models were trained on ImageNet. We use similar normalization and sizing.
    # While Tiny ImageNet images are 64x64, resizing to 224x224 is common practice
    # But SOTA used this (64x64), so we do too for fairness.
    # For 224x224 resizing (common), use tinyimagenet_imgnet_style.py 
    # we also added cifar-style to measure YOPO's transferability 
    
    if transform_type == "cifar":
        normalize = transforms.Normalize(mean=[0.4914, 0.4822, 0.4465],
                                         std=[0.2023, 0.1994, 0.2010])

        train_transform = transforms.Compose([
            transforms.Resize(32),
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ])

        # For validation/testing, we use a deterministic CenterCrop.
        test_transform = transforms.Compose([
            transforms.Resize(32),
            transforms.ToTensor(),
            normalize,
        ])
        
    elif transform_type == "tinyimagenet":        
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225])

        train_transform = transforms.Compose([
            transforms.RandomCrop(64, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ])

        # For validation/testing, we use a deterministic CenterCrop.
        test_transform = transforms.Compose([
            transforms.ToTensor(),
            normalize,
        ])
    else:
        # (default) imagenet
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225])

        train_transform = transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ])

        # For validation/testing, we use a deterministic CenterCrop.
        test_transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            normalize,
        ])

    # --- 3. Create Training Dataset ---
    # The training folder is structured perfectly for ImageFolder.
    train_dataset = datasets.ImageFolder(train_dir, transform=train_transform)
    num_classes = len(train_dataset.classes)
    
    # We need the class_to_idx mapping to ensure the validation labels are consistent.
    class_to_idx = train_dataset.class_to_idx
    
    # --- 4. Create Validation (Test) Dataset ---
    # The validation folder requires our custom Dataset class.
    test_dataset = TinyImageNetValDataset(val_dir, class_to_idx=class_to_idx, transform=test_transform)
    
    print(f"Dataset loaded: {len(train_dataset)} training samples and {len(test_dataset)} testing samples.")
    print(f"Number of classes: {num_classes}")

    # --- 5. Create DataLoaders ---
    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    test_loader = DataLoader(
        dataset=test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, test_loader, num_classes

if __name__ == '__main__':
    # This block demonstrates how to use the function and verifies the output.
    # It will only run when you execute `python tinyimagenet.py` directly.
    
    BATCH_SIZE = 64
    # IMPORTANT: Update this path to where you have saved the Tiny ImageNet data
    DATA_DIR = './tiny-imagenet-200' 

    print(f"--- Loading Tiny ImageNet Dataset from '{DATA_DIR}' ---")
    try:
        train_loader, test_loader, num_classes = get_tinyimagenet_loaders(
            batch_size=BATCH_SIZE, 
            data_dir=DATA_DIR
        )

        print("\n--- Verifying DataLoaders ---")
        print(f"Number of training batches: {len(train_loader)}")
        print(f"Number of testing batches: {len(test_loader)}")
        print(f"Number of classes detected: {num_classes}")

        # Get one batch of training data to verify shapes
        images, labels = next(iter(train_loader))
        print("\n--- Verifying Batch Shapes ---")
        print(f"Shape of a batch of images: {images.shape}")
        print(f"  - Batch size: {images.shape[0]}")
        print(f"  - Channels: {images.shape[1]}")
        print(f"  - Image size: {images.shape[2]}x{images.shape[3]}")
        print(f"Shape of a batch of labels: {labels.shape}")
        
    except FileNotFoundError as e:
        print(f"\nError: {e}")
