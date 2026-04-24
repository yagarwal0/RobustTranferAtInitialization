# training/trainer.py

import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
import time
from pruning.yopo_utils import mask_gradients

def train(model, trainloader, optimizer, scheduler, device):
    """
    Training loop for one epoch with gradient masking.
    """
    model.train()
    criterion = nn.CrossEntropyLoss()
    scaler = GradScaler()
    train_loss = 0
    correct = 0
    total = 0

    for batch_idx, (inputs, targets) in enumerate(trainloader):
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()

        with autocast():
            outputs = model(inputs)
            loss = criterion(outputs, targets)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        train_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

    scheduler.step()
    acc = 100. * correct / total
    print(f'Train Loss: {train_loss/(batch_idx+1):.3f} | Acc: {acc:.2f}% ({correct}/{total})')


def train_with_mask(model, trainloader, optimizer, scheduler, device):
    """
    Training loop for one epoch with gradient masking.
    """
    model.train()
    criterion = nn.CrossEntropyLoss()
    scaler = GradScaler()
    train_loss = 0
    correct = 0
    total = 0

    for batch_idx, (inputs, targets) in enumerate(trainloader):
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()

        with autocast():
            outputs = model(inputs)
            loss = criterion(outputs, targets)

        scaler.scale(loss).backward()
        mask_gradients(model) # Freeze pruned weights
        scaler.step(optimizer)
        scaler.update()

        train_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

    scheduler.step()
    acc = 100. * correct / total
    print(f'Train Loss: {train_loss/(batch_idx+1):.3f} | Acc: {acc:.2f}% ({correct}/{total})')

def test(model, testloader, device):
    """
    Evaluation loop.
    """
    model.eval()
    criterion = nn.CrossEntropyLoss()
    test_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(testloader):
            inputs, targets = inputs.to(device), targets.to(device)
            with autocast():
                outputs = model(inputs)
                loss = criterion(outputs, targets)

            test_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += (predicted == targets).sum().item()

    acc = 100. * correct / total
    print(f'Test Loss: {test_loss/(batch_idx+1):.3f} | Acc: {acc:.2f}% ({correct}/{total})')
    return acc