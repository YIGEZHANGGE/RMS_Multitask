# RMS_Multitask

ResNet-18 multi-task deep learning model for simultaneous prediction of neoadjuvant chemotherapy response (NACr) and disease-free survival (DFS) in pediatric head and neck rhabdomyosarcoma.

## Paper

**深度学习多任务模型预测儿童头颈部横纹肌肉瘤新辅助化疗反应及无病生存期的多中心研究**

Wang S, Mei L, Liu Y, Fang J, Peng Y, Su Y, Zhang G, Ni X.

*Multicenter study of deep learning multitask model for predicting neoadjuvant chemotherapy response and disease-free survival of pediatric head and neck rhabdomyosarcoma.*

## Requirements

Python 3.7+, PyTorch ≥ 1.11, torchvision

```bash
pip install torch torchvision
```

## Usage

```python
from resnet18_multitask import RMSMultitaskModel

model = RMSMultitaskModel(freeze_backbone=True)

# Input: triplanar 224×224 slices (axial, coronal, sagittal)
nacr_logits, dfs_risk = model(axial_slice, coronal_slice, sagittal_slice)
```

Or run the shape check:

```bash
python resnet18_multitask.py
```

## Architecture

- **Backbone**: ResNet-18 (ImageNet pretrained, frozen conv layers)
- **Feature extraction**: 2.5D triplanar (axial + coronal + sagittal) → channel-wise concatenation
- **Encoder**: 4-layer DNN (32→128→32) with BatchNorm + ReLU + Dropout(0.5)
- **Heads**: NACr classifier (FC + Softmax) + DFS survival head (Cox PH)
- **Loss**: CrossEntropy + Cox negative partial likelihood (equal weight)

## Data Availability

MRI images cannot be shared due to patient privacy regulations. De-identified radiomics feature matrices may be available upon reasonable request to the corresponding author.

## License

This repository is released for academic research purposes.
