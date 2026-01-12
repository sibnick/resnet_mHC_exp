# 4-Model ResNet50 Comparison Report

## Experiment Settings
- **Dataset**: cifar10
- **Epochs**: 50
- **Batch Size**: 128
- **Learning Rate**: 0.001
- **Subset Size**: Full

## Final Results

| Model | Final Train Acc | Final Val Acc | Final Val Loss | Time |
| :--- | :---: | :---: | :---: | :---: |
| ResNet50 | 75.80% | 79.63% | 0.6147 | 330.98s |
| mHC-ResNet50 | 92.88% | 85.68% | 0.4849 | 572.45s |
| xResNet50 | 97.27% | 86.03% | 0.6818 | 338.58s |
| xResNet50_mhc | 97.12% | 85.20% | 0.6439 | 623.16s |

## Visualizations

### Comparison Plots
![Training Loss](grouped_train_loss.png)
![Validation Loss](grouped_val_loss.png)
![Training Accuracy](grouped_train_acc.png)
![Validation Accuracy](grouped_val_acc.png)

## Conclusion
The **xResNet50** performed best in terms of final validation accuracy on cifar10.