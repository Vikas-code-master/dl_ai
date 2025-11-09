import argparse
import os
import random
from dataclasses import dataclass
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from torchsummary import summary


@dataclass
class TrainConfig:
    data_dir: str
    batch_size: int
    epochs: int
    lr: float
    weight_decay: float
    num_workers: int
    seed: int
    resize: int
    save_path: str


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_transforms(resize: int) -> Tuple[transforms.Compose, transforms.Compose]:
    # CIFAR-10 standard normalization
    cifar10_mean = (0.4914, 0.4822, 0.4465)
    cifar10_std = (0.2470, 0.2435, 0.2616)

    train_transform = transforms.Compose([
        transforms.Resize((resize, resize)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(cifar10_mean, cifar10_std),
    ])

    val_transform = transforms.Compose([
        transforms.Resize((resize, resize)),
        transforms.ToTensor(),
        transforms.Normalize(cifar10_mean, cifar10_std),
    ])

    return train_transform, val_transform


def get_dataloaders(config: TrainConfig) -> Tuple[DataLoader, DataLoader, List[str]]:
    train_t, val_t = get_transforms(config.resize)
    train_ds = datasets.CIFAR10(root=config.data_dir, train=True, download=True, transform=train_t)
    val_ds = datasets.CIFAR10(root=config.data_dir, train=False, download=True, transform=val_t)

    train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True, num_workers=config.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=config.batch_size, shuffle=False, num_workers=config.num_workers, pin_memory=True)

    return train_loader, val_loader, train_ds.classes


def build_model(num_classes: int) -> nn.Module:
    model = models.resnet18(pretrained=False)
    # Replace the classifier for CIFAR-10 (10 classes)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def train_one_epoch(model: nn.Module, loader: DataLoader, criterion: nn.Module, optimizer: optim.Optimizer, device: torch.device) -> Tuple[float, float]:
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> Tuple[float, float, np.ndarray, np.ndarray]:
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    all_preds: List[int] = []
    all_targets: List[int] = []

    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            outputs = model(inputs)
            loss = criterion(outputs, targets)

            running_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

            all_preds.extend(predicted.detach().cpu().numpy().tolist())
            all_targets.extend(targets.detach().cpu().numpy().tolist())

    epoch_loss = running_loss / total
    epoch_acc = correct / total

    return epoch_loss, epoch_acc, np.array(all_targets), np.array(all_preds)


def plot_curves(train_losses: List[float], val_losses: List[float], train_accs: List[float], val_accs: List[float], out_path: str) -> None:
    epochs = range(1, len(train_losses) + 1)
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_losses, label="Train Loss")
    plt.plot(epochs, val_losses, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Loss Curves")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs, train_accs, label="Train Acc")
    plt.plot(epochs, val_accs, label="Val Acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Accuracy Curves")
    plt.legend()

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def predict_image(image_path: str, model: nn.Module, transform: transforms.Compose, classes: List[str], device: torch.device) -> None:
    if not os.path.exists(image_path):
        print(f"Sample image not found at '{image_path}'. Skipping prediction demo.")
        return

    model.eval()
    img = Image.open(image_path).convert("RGB")
    tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(tensor)
        _, predicted = outputs.max(1)

    pred_idx = int(predicted.item())
    pred_class = classes[pred_idx] if 0 <= pred_idx < len(classes) else str(pred_idx)
    print(f"Predicted class for '{image_path}': {pred_class}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ResNet-18 on CIFAR-10 from scratch")
    parser.add_argument("--data-dir", type=str, default="./data", help="Directory to store CIFAR-10 data")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs (>=10)")
    parser.add_argument("--lr", type=float, default=0.1, help="Learning rate")
    parser.add_argument("--weight-decay", type=float, default=5e-4, help="Weight decay")
    parser.add_argument("--num-workers", type=int, default=4, help="Dataloader workers")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--resize", type=int, default=224, help="Input image size (e.g., 224)")
    parser.add_argument("--save-path", type=str, default="resnet18_cifar10.pth", help="Path to save trained model")
    parser.add_argument("--sample-image", type=str, default="sample.png", help="Path to demo image for prediction")
    args = parser.parse_args()

    # Ensure minimum epoch requirement
    if args.epochs < 10:
        print("Epochs < 10 provided; overriding to 10 to satisfy requirement.")
        args.epochs = 10

    config = TrainConfig(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        num_workers=args.num_workers,
        seed=args.seed,
        resize=args.resize,
        save_path=args.save_path,
    )

    set_seed(config.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, val_loader, classes = get_dataloaders(config)

    model = build_model(num_classes=len(classes))
    model.to(device)

    try:
        summary(model, input_size=(3, config.resize, config.resize))
    except Exception as e:
        # Model summary is optional; continue if it fails due to environment constraints
        print(f"Model summary skipped: {e}")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=config.lr, momentum=0.9, weight_decay=config.weight_decay)
    scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[60, 120, 160], gamma=0.2)

    train_losses: List[float] = []
    val_losses: List[float] = []
    train_accs: List[float] = []
    val_accs: List[float] = []

    for epoch in range(1, config.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        print(f"Epoch {epoch:02d}/{config.epochs} | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")

    # Final evaluation on train and validation sets for metrics
    train_loss, train_acc, y_train_true, y_train_pred = evaluate(model, train_loader, criterion, device)
    val_loss, val_acc, y_val_true, y_val_pred = evaluate(model, val_loader, criterion, device)

    print("\nFinal Metrics:")
    print(f"Final Training Accuracy: {train_acc:.4f}")
    print(f"Final Validation Accuracy: {val_acc:.4f}")

    cm = confusion_matrix(y_val_true, y_val_pred)
    print("Confusion Matrix (Validation):")
    print(cm)

    print("Classification Report (Validation):")
    print(classification_report(y_val_true, y_val_pred, target_names=classes))

    # Plot curves
    plot_out = "training_curves.png"
    plot_curves(train_losses, val_losses, train_accs, val_accs, plot_out)
    print(f"Saved training curves to {plot_out}")

    # Save model
    torch.save(model.state_dict(), config.save_path)
    print(f"Saved model to {config.save_path}")

    # Demo prediction
    _, val_transform = get_transforms(config.resize)
    predict_image(args.sample_image, model, val_transform, classes, device)


if __name__ == "__main__":
    main()
