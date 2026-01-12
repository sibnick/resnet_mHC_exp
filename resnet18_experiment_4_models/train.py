import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torchvision.models import resnet18
from fastai.vision.models.xresnet import xresnet18
import matplotlib.pyplot as plt
import time
import os
import argparse
import sys

# Add parent directory to path to import resnet_mhc and mhc_xresnet
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from resnet_mhc import resnet18_mhc
from mhc_xresnet import xresnet18_mhc

def parse_args():
    parser = argparse.ArgumentParser(description="4-Model ResNet18 Comparison Experiment")
    parser.add_argument("--dataset", type=str, default="cifar10", choices=["cifar10", "imagenet"],
                        help="Dataset to use (default: cifar10)")
    parser.add_argument("--data_path", type=str, default="./data",
                        help="Path to dataset root")
    parser.add_argument("--epochs", type=int, default=10,
                        help="Number of epochs to train")
    parser.add_argument("--batch_size", type=int, default=128,
                        help="Batch size")
    parser.add_argument("--lr", type=float, default=0.001,
                        help="Learning rate")
    parser.add_argument("--subset", type=int, default=None,
                        help="Use a subset of the dataset for faster training (e.g., 2000)")
    parser.add_argument("--precision", type=str, default="fp32", choices=["fp32", "bf16"],
                        help="Training precision (default: fp32)")
    return parser.parse_args()

def get_dataloaders(args):
    if args.dataset == "cifar10":
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])
        
        trainset = torchvision.datasets.CIFAR10(root=args.data_path, train=True, download=True, transform=transform_train)
        testset = torchvision.datasets.CIFAR10(root=args.data_path, train=False, download=True, transform=transform_test)
        num_classes = 10
        
    elif args.dataset == "imagenet":
        transform_train = transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        transform_test = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        
        trainset = torchvision.datasets.ImageNet(root=args.data_path, split='train', transform=transform_train)
        testset = torchvision.datasets.ImageNet(root=args.data_path, split='val', transform=transform_test)
        num_classes = 1000

    if args.subset:
        train_indices = torch.randperm(len(trainset))[:args.subset]
        trainset = torch.utils.data.Subset(trainset, train_indices)
        test_indices = torch.randperm(len(testset))[:max(args.subset // 4, 100)]
        testset = torch.utils.data.Subset(testset, test_indices)

    trainloader = torch.utils.data.DataLoader(trainset, batch_size=args.batch_size, shuffle=True, num_workers=2)
    testloader = torch.utils.data.DataLoader(testset, batch_size=args.batch_size, shuffle=False, num_workers=2)
    
    return trainloader, testloader, num_classes

def train_epoch(model, loader, criterion, optimizer, device, precision="fp32"):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(precision == "bf16")):
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
    return running_loss / len(loader), 100. * correct / total

def validate(model, loader, criterion, device, precision="fp32"):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(precision == "bf16")):
                outputs = model(inputs)
                loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
    return running_loss / len(loader), 100. * correct / total

def plot_grouped_metrics(all_histories, save_dir):
    epochs = range(1, len(next(iter(all_histories.values()))["train_loss"]) + 1)
    
    metrics = ["train_loss", "val_loss", "train_acc", "val_acc"]
    titles = ["Training Loss", "Validation Loss", "Training Accuracy (%)", "Validation Accuracy (%)"]
    
    for metric, title in zip(metrics, titles):
        plt.figure(figsize=(10, 6))
        for model_name, history in all_histories.items():
            plt.plot(epochs, history[metric], label=model_name)
        
        plt.title(title)
        plt.xlabel('Epochs')
        plt.ylabel(title.split(' (')[0])
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f"grouped_{metric}.png"))
        plt.close()

def run_experiment(model, trainloader, testloader, device, epochs, name, precision="fp32"):
    print(f"\nEvaluating {name} (precision={precision})...")
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    history = {
        "train_loss": [], "train_acc": [],
        "val_loss": [], "val_acc": []
    }
    
    start_time = time.time()
    for epoch in range(epochs):
        train_loss, train_acc = train_epoch(model, trainloader, criterion, optimizer, device, precision)
        val_loss, val_acc = validate(model, testloader, criterion, device, precision)
        
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        
        print(f"Epoch {epoch+1}/{epochs} | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.2f}%")
              
    duration = time.time() - start_time
    return history, duration

def generate_report(args, all_histories, all_durations):
    report = f"""# 4-Model ResNet18 Comparison Report

## Experiment Settings
- **Dataset**: {args.dataset}
- **Epochs**: {args.epochs}
- **Batch Size**: {args.batch_size}
- **Learning Rate**: {args.lr}
- **Subset Size**: {args.subset if args.subset else 'Full'}

## Final Results

| Model | Final Train Acc | Final Val Acc | Final Val Loss | Time |
| :--- | :---: | :---: | :---: | :---: |
"""
    for name in all_histories:
        h = all_histories[name]
        d = all_durations[name]
        report += f"| {name} | {h['train_acc'][-1]:.2f}% | {h['val_acc'][-1]:.2f}% | {h['val_loss'][-1]:.4f} | {d:.2f}s |\n"

    report += """
## Visualizations

### Comparison Plots
![Training Loss](grouped_train_loss.png)
![Validation Loss](grouped_val_loss.png)
![Training Accuracy](grouped_train_acc.png)
![Validation Accuracy](grouped_val_acc.png)

## Conclusion
"""
    # Simple conclusion: best val acc
    best_model = max(all_histories, key=lambda k: all_histories[k]['val_acc'][-1])
    report += f"The **{best_model}** performed best in terms of final validation accuracy on {args.dataset}."
    
    save_dir = "resnet18_experiment_4_models"
    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, "REPORT.md"), "w") as f:
        f.write(report)
    print(f"\nReport generated: {save_dir}/REPORT.md")

def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | Precision: {args.precision}")
    
    if device.type == "cuda":
        torch.set_float32_matmul_precision('high')
        print("TF32 matmul precision enabled.")
    
    trainloader, testloader, num_classes = get_dataloaders(args)
    
    models_to_test = {
        "ResNet18": resnet18(num_classes=num_classes),
        "mHC-ResNet18": resnet18_mhc(n=4, num_classes=num_classes),
        "xResNet18": xresnet18(n_out=num_classes),
        "xResNet18_mhc": xresnet18_mhc(n_out=num_classes, n=4)
    }
    
    all_histories = {}
    all_durations = {}
    
    for name, model in models_to_test.items():
        model = model.to(device)
        print(f"Compiling {name}...")
        model = torch.compile(model)
        history, duration = run_experiment(model, trainloader, testloader, device, args.epochs, name, args.precision)
        all_histories[name] = history
        all_durations[name] = duration
        
    plot_grouped_metrics(all_histories, "resnet18_experiment_4_models")
    generate_report(args, all_histories, all_durations)

if __name__ == "__main__":
    main()
