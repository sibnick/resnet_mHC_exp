# 4-Model ResNet18 Comparison Report

## Experiment Settings
- **Dataset**: cifar10
- **Epochs**: 1
- **Batch Size**: 128
- **Learning Rate**: 0.001
- **Subset Size**: 200

## Final Results

| Model | Final Train Acc | Final Val Acc | Final Val Loss | Time |
| :--- | :---: | :---: | :---: | :---: |
| ResNet18 | 13.00% | 11.00% | 2.3127 | 2.21s |
| mHC-ResNet18 | 12.50% | 13.00% | 2.2554 | 11.65s |
| xResNet18 | 12.00% | 10.00% | 3.5864 | 2.10s |
| xResNet18_mhc | 14.00% | 12.00% | 2.6021 | 11.81s |

## Visualizations

### Comparison Plots
![Training Loss](grouped_train_loss.png)
![Validation Loss](grouped_val_loss.png)
![Training Accuracy](grouped_train_acc.png)
![Validation Accuracy](grouped_val_acc.png)

## Conclusion
The **mHC-ResNet18** performed best in terms of final validation accuracy on cifar10.