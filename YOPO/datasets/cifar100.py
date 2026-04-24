# data/cifar100.py

import torch
from torchvision.datasets import CIFAR100
from torchvision import transforms
from torch.utils.data import DataLoader

def get_cifar100_loaders(batch_size=128, num_workers=2, data_root='./data'):
    """
    Returns the CIFAR-100 train and test data loaders.
    """
    # Define transformations for training and testing data
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
        
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
    ])

    # Load CIFAR100 datasets
    trainset = CIFAR100(root=data_root,
                        train=True,
                        download=True,
                        transform=transform_train)
    testset = CIFAR100(root=data_root,
                       train=False,
                       download=True,
                       transform=transform_test)

    # Create data loaders
    trainloader = DataLoader(trainset,
                               batch_size=batch_size,
                               shuffle=True,
                               num_workers=num_workers)
    testloader = DataLoader(testset,
                              batch_size=batch_size,
                              shuffle=False,
                              num_workers=num_workers)

    print("CIFAR100 dataset loaded and data loaders created.")
    return trainloader, testloader