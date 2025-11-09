import argparse
import os
from typing import List

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms


CIFAR10_CLASSES: List[str] = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]


def get_transform(resize: int) -> transforms.Compose:
    cifar10_mean = (0.4914, 0.4822, 0.4465)
    cifar10_std = (0.2470, 0.2435, 0.2616)
    return transforms.Compose([
        transforms.Resize((resize, resize)),
        transforms.ToTensor(),
        transforms.Normalize(cifar10_mean, cifar10_std),
    ])


def build_model(num_classes: int) -> nn.Module:
    model = models.resnet18(pretrained=False)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def predict_image(image_path: str, model_path: str, resize: int) -> None:
    if not os.path.exists(image_path):
        print(f"Image not found: {image_path}")
        return
    if not os.path.exists(model_path):
        print(f"Model weights not found: {model_path}")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_model(num_classes=len(CIFAR10_CLASSES))
    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    transform = get_transform(resize)
    img = Image.open(image_path).convert("RGB")
    tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(tensor)
        _, predicted = outputs.max(1)

    idx = int(predicted.item())
    pred_class = CIFAR10_CLASSES[idx] if 0 <= idx < len(CIFAR10_CLASSES) else str(idx)
    print(f"Predicted class: {pred_class}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Inference script for ResNet-18 CIFAR-10 model")
    parser.add_argument("image_path", type=str, help="Path to input image")
    parser.add_argument("--model-path", type=str, default="/home/azureuser/divakar_projects/dl_ai/ChatBot", help="Path to model weights")
    parser.add_argument("--resize", type=int, default=224, help="Resize shorter side to this (as used in training)")
    args = parser.parse_args()

    predict_image(args.image_path, args.model_path, args.resize)


if __name__ == "__main__":
    main()




