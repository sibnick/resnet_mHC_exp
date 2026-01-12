import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import time
import psutil
import os
from resnet_mhc import resnet18_mhc
from torchvision.models import resnet18

def get_memory_usage():
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024) # MB

def train_model(model, trainloader, valloader, device, epochs=5, name="Model"):
    print(f"\nTraining {name}...")
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    results = {
        "loss": [],
        "accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
        "epoch_time": [],
        "throughput": [],
        "memory": []
    }
    
    model.train()
    for epoch in range(epochs):
        start_time = time.time()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for i, data in enumerate(trainloader, 0):
            inputs, labels = data[0].to(device), data[1].to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
        epoch_duration = time.time() - start_time
        throughput = total / epoch_duration if epoch_duration > 0 else 0
        accuracy = 100 * correct / total
        avg_loss = running_loss / len(trainloader)
        mem_usage = get_memory_usage()
        
        results["loss"].append(avg_loss)
        results["accuracy"].append(accuracy)
        results["epoch_time"].append(epoch_duration)
        results["throughput"].append(throughput)
        results["memory"].append(mem_usage)
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for data in valloader:
                images, labels = data[0].to(device), data[1].to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
        
        avg_val_loss = val_loss / len(valloader)
        val_accuracy = 100 * val_correct / val_total
        results["val_loss"].append(avg_val_loss)
        results["val_accuracy"].append(val_accuracy)
        
        model.train()
        
        print(f"[{name}] Epoch {epoch + 1}: Loss={avg_loss:.4f}, Acc={accuracy:.2f}%, ValLoss={avg_val_loss:.4f}, ValAcc={val_accuracy:.2f}%, Time={epoch_duration:.2f}s, Mem={mem_usage:.2f}MB")
        
    return results

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load CIFAR-10
    transform = transforms.Compose([
        transforms.Resize(32), # Smaller size for faster training
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    # Using small subset for fast demo
    trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=512, shuffle=True)
    # Subset of 2000 images
    # train_subset = torch.utils.data.Subset(trainset, range(2000))
    # trainloader = torch.utils.data.DataLoader(train_subset, batch_size=64, shuffle=True)
    
    testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
    testloader = torch.utils.data.DataLoader(testset, batch_size=512, shuffle=False)
    # test_subset = torch.utils.data.Subset(testset, range(500))
    # testloader = torch.utils.data.DataLoader(test_subset, batch_size=64, shuffle=False)
    
    # Models
    # Standard ResNet18 (modified for CIFAR-10 classes)
    model_std = resnet18(num_classes=10)
    # mHC ResNet18
    model_mhc = resnet18_mhc(n=4, num_classes=10)
    
    epochs = 50
    results_std = train_model(model_std, trainloader, testloader, device, epochs=epochs, name="Standard-ResNet18")
    results_mhc = train_model(model_mhc, trainloader, testloader, device, epochs=epochs, name="mHC-ResNet18")
    
    # Final Comparison Report
    print("\n" + "="*40)
    print("FINAL COMPARISON REPORT")
    print("="*40)
    print(f"{'Metric':<20} | {'Standard':<15} | {'mHC-ResNet':<15}")
    print("-" * 55)
    
    def avg(lst): return sum(lst) / len(lst)
    
    print(f"{'Avg Epoch Time (s)':<20} | {avg(results_std['epoch_time']):>15.2f} | {avg(results_mhc['epoch_time']):>15.2f}")
    print(f"{'Avg Throughput (img/s)':<20} | {avg(results_std['throughput']):>15.2f} | {avg(results_mhc['throughput']):>15.2f}")
    print(f"{'Avg Memory (MB)':<20} | {avg(results_std['memory']):>15.2f} | {avg(results_mhc['memory']):>15.2f}")
    print(f"{'Final Loss':<20} | {results_std['loss'][-1]:>15.4f} | {results_mhc['loss'][-1]:>15.4f}")
    print(f"{'Final Accuracy (%)':<20} | {results_std['accuracy'][-1]:>15.2f} | {results_mhc['accuracy'][-1]:>15.2f}")
    print(f"{'Final Val Loss':<20} | {results_std['val_loss'][-1]:>15.4f} | {results_mhc['val_loss'][-1]:>15.4f}")
    print(f"{'Final Val Acc (%)':<20} | {results_std['val_accuracy'][-1]:>15.2f} | {results_mhc['val_accuracy'][-1]:>15.2f}")
    print("="*40)

if __name__ == "__main__":
    main()
