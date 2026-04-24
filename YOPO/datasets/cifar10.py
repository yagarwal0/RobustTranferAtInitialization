# data/cifar10.py

import torch
from torchvision.datasets import CIFAR10
from torchvision import transforms
from torch.utils.data import DataLoader

def get_cifar10_loaders(batch_size=128, num_workers=2, data_root='./data'):
    """
    Returns the CIFAR-10 train and test data loaders.
    """
    # Normalization statistics for the CIFAR-10 dataset
    # These are the standard, commonly used values
    cifar10_mean = (0.4914, 0.4822, 0.4465)
    cifar10_std = (0.2023, 0.1994, 0.2010)

    # Define transformations for training and testing data
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(cifar10_mean, cifar10_std),
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(cifar10_mean, cifar10_std),
    ])

    # Load CIFAR10 datasets
    trainset = CIFAR10(root=data_root,
                       train=True,
                       download=True,
                       transform=transform_train)
                       
    testset = CIFAR10(root=data_root,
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

    print("CIFAR-10 dataset loaded and data loaders created.")
    return trainloader, testloader