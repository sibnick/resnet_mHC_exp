# 4-Model ResNet18 Comparison Report

## Experiment Settings
- **Dataset**: cifar10
- **Epochs**: 50
- **Batch Size**: 128
- **Learning Rate**: 0.001
- **Subset Size**: Full

## Final Results

| Model | Final Train Acc | Final Val Acc | Final Val Loss | Time |
| :--- | :---: | :---: | :---: | :---: |
| ResNet18 | 91.71% | 84.55% | 0.5212 | 130.34s |
| mHC-ResNet18 | 92.99% | 83.99% | 0.6022 | 199.74s |
| xResNet18 | 96.11% | 84.36% | 0.6511 | 137.43s |
| xResNet18_mhc | 95.96% | 84.02% | 0.6874 | 208.50s |

## Visualizations

### Comparison Plots
![Training Loss](grouped_train_loss.png)
![Validation Loss](grouped_val_loss.png)
![Training Accuracy](grouped_train_acc.png)
![Validation Accuracy](grouped_val_acc.png)

## Conclusion
The **ResNet18** performed best in terms of final validation accuracy on cifar10.