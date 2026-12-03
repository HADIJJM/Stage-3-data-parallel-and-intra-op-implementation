"""Members 1-2 sequential workload extracted from the Member 5 handoff.
Only prepare_mnist gains an explicit download flag (default: offline).
"""
from dataclasses import dataclass
from typing import Optional
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms

DEVICE = torch.device("cpu")

@dataclass
class MNISTData:
    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    train_count: int
    val_count: int
    test_count: int

def prepare_mnist(
    data_dir: str = "./data",
    batch_size: int = 128,
    train_size: Optional[int] = None,
    seed: int = 42,
    download: bool = False,
) -> MNISTData:
    """Return reproducible MNIST train/validation/test loaders.

    train_size=None: use all 55,000 training examples.
    train_size=N: use a fixed subset of N training examples (1 <= N <= 55,000).
    """
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    if train_size is not None and not (1 <= train_size <= 55_000):
        raise ValueError("train_size must be between 1 and 55000")

    transform = transforms.ToTensor()  # [0,255] uint8 -> [0,1] float32
    full_train = datasets.MNIST(root=data_dir, train=True, download=download, transform=transform)
    test_data = datasets.MNIST(root=data_dir, train=False, download=download, transform=transform)

    train_data, val_data = random_split(
        full_train,
        [55_000, 5_000],
        generator=torch.Generator().manual_seed(seed),
    )
    if train_size is not None:
        train_data = Subset(train_data, range(train_size))

    train_loader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(seed),
    )
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False, num_workers=0)

    return MNISTData(
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        train_count=len(train_data),
        val_count=len(val_data),
        test_count=len(test_data),
    )

class SequentialCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))

def train_one_epoch(model, loader, optimizer, criterion, device=DEVICE):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        n = y.size(0)
        total_loss += loss.item() * n
        correct += (logits.argmax(dim=1) == y).sum().item()
        total += n
    if total == 0:
        raise ValueError("Training loader must not be empty")
    return {"loss": total_loss / total, "accuracy": correct / total}

def evaluate_model(model, loader, criterion, device=DEVICE):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            n = y.size(0)
            total_loss += loss.item() * n
            correct += (logits.argmax(dim=1) == y).sum().item()
            total += n
    if total == 0:
        raise ValueError("Evaluation loader must not be empty")
    return {"loss": total_loss / total, "accuracy": correct / total}
