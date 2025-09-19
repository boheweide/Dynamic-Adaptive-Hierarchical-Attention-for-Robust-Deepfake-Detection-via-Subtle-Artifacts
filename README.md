# Beyond the Naked Eye: Dynamic Adaptive Hierarchical Attention for Robust Deepfake Detection via Subtle Artifacts


A PyTorch implementation of DAHANet, a novel neural network architecture that combines spatial and frequency domain features for deepfake detection and image classification tasks.

## Features

- **DAHANet**: A Dynamic Adaptive Hierarchical Attention Network, named DAHANet, for robust deepfake detection
- **DADCT**: a Dynamic Adaptive Discrete Cosine Transform(DADCT) that comprehensively captures suble frequency-domain artifacts, compensating for the inherent limitations of spatial artifacts and signiffcantly enhancing the robustness of deepfake detection models.
- **HA Transformer**: a Hierarchical Attention (HA) Transformer equipped with a Cross-Scale Attention Reconstruction(CSAR) mechanism to simultaneously capture global and local forgery features. A novel Weighing Scale Attention(WSA) is incorporated to facilitate efffcient multi-scale interactions, enabling precise detection of subtle nonlinear artifacts in facial images.
- **TAF**: a Tree-structured Attention Fusion (TAF)mechanism to progressively integrate spatial forgery and frequency-domain forgery features, enabling comprehensive representation and effectively capturing the intricate dependencies between the two feature types.

- **Adaptive Filtering**: Multi-band frequency filtering (low, middle, high, all-pass)
- **Comprehensive Evaluation**: ROC curves, precision-recall curves, EER calculation

## Architecture Overview

```
Input Image
    │
    ├─── Spatial Branch (ResNet-50)
    │    └─── Spatial Features
    │
    └─── Frequency Branch (DADCT)
         └─── Frequency Features
              │
              ├─── HA Transformer Blocks
              │    ├─── Multi-Head Self-Attention (MHSA)
              │    └─── Cross-Scale Attention Reconstruction (CSAR)
              │
              └─── Tree Attention Fusion
                   └─── Final Classification
```

## Installation

```bash
git clone https://github.com/boheweide/Dynamic-Adaptive-Hierarchical-Attention-for-Robust-Deepfake-Detection-via-Subtle-Artifacts.git
cd DAHA-Network
pip install -r requirements.txt
```

### Requirements

- Python >= 3.8
- PyTorch >= 1.9.0
- torchvision >= 0.10.0
- einops >= 0.4.0
- numpy >= 1.21.0
- scikit-learn >= 1.0.0
- matplotlib >= 3.3.0
- Pillow >= 8.3.0

## Dataset Structure

Organize your dataset in the following structure:

```
dataset/
├── train/
│   ├── Real/
│   │   ├── image1.jpg
│   │   ├── image2.jpg
│   │   └── ...
│   └── Fake/
│       ├── image1.jpg
│       ├── image2.jpg
│       └── ...
├── val/
│   ├── Real/
│   └── Fake/
└── test/
    ├── Real/
    └── Fake/
```

## Quick Start

### 1. Training

#### Using Python Script
```bash
python examples/train.py \
    --train_dir /path/to/dataset/train \
    --val_dir /path/to/dataset/val \
    --save_dir ./checkpoints \
    --epochs 15 \
    --batch_size 8 \
    --learning_rate 0.0001 \
    --balance_dataset
```

#### Using Bash Script
```bash
# Make script executable
chmod +x scripts/train.sh

# Run training
./scripts/train.sh \
    --train_dir /path/to/dataset/train \
    --val_dir /path/to/dataset/val \
    --save_dir ./checkpoints \
    --epochs 15 \
    --batch_size 8 \
    --learning_rate 0.0001
```

### 2. Testing

#### Using Python Script
```bash
python examples/test.py \
    --test_dir /path/to/dataset/test \
    --model_path ./checkpoints/best_model_acc.pth \
    --save_dir ./test_results \
    --batch_size 8
```

#### Using Bash Script
```bash
# Make script executable
chmod +x scripts/test.sh

# Run testing
./scripts/test.sh \
    --test_dir /path/to/dataset/test \
    --model_path ./checkpoints/best_model_acc.pth \
    --save_dir ./test_results
```

### 3. Inference on Single Image

```python
import torch
from models import DAHANet
from config import Config
from PIL import Image
from torchvision import transforms

# Setup
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
config = Config(image_size=(224, 224), num_classes=2)
model = DAHANet(config).to(device)

# Load trained weights
model.load_state_dict(torch.load('path/to/model.pth'))
model.eval()

# Preprocess image
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

image = Image.open('path/to/image.jpg').convert('RGB')
input_tensor = transform(image).unsqueeze(0).to(device)

# Predict
with torch.no_grad():
    outputs = model(input_tensor)
    probabilities = torch.softmax(outputs, dim=1)
    predicted_class = torch.argmax(probabilities, dim=1)
    confidence = probabilities.max().item()

print(f"Prediction: {'Fake' if predicted_class.item() == 0 else 'Real'}")
print(f"Confidence: {confidence:.4f}")
```

## Training Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--train_dir` | str | required | Training data directory |
| `--val_dir` | str | required | Validation data directory |
| `--save_dir` | str | ./checkpoints | Directory to save models |
| `--epochs` | int | 15 | Number of training epochs |
| `--batch_size` | int | 8 | Batch size for training |
| `--learning_rate` | float | 0.0001 | Learning rate |
| `--image_size` | int int | 224 224 | Input image dimensions |
| `--n_feats` | int | 16 | Number of feature channels |
| `--n_heads` | int | 4 | Number of attention heads |
| `--n_layers` | int | 2 | Number of transformer layers |
| `--token_size` | int | 5 | Size of image tokens |
| `--balance_dataset` | flag | False | Balance dataset by oversampling |

## Testing Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--test_dir` | str | required | Test data directory |
| `--model_path` | str | required | Path to trained model weights |
| `--save_dir` | str | None | Directory to save results and plots |
| `--batch_size` | int | 8 | Batch size for testing |
| `--image_size` | int int | 224 224 | Input image dimensions |

## Evaluation Metrics

The testing script provides comprehensive evaluation metrics:

- **Accuracy**: Overall classification accuracy
- **AUC**: Area Under the ROC Curve
- **EER**: Equal Error Rate
- **Confusion Matrix**: True/False positives and negatives
- **Classification Report**: Precision, recall, F1-score per class
- **ROC Curve**: Visual representation of TPR vs FPR
- **Precision-Recall Curve**: Visual representation of precision vs recall

## Model Configuration

The model accepts various configuration parameters through the `Config` class:

```python
from config import Config

config = Config(
    image_size=(224, 224),      # Input image size
    n_feats=32,                 # Number of feature channels
    n_heads=4,                  # Number of attention heads
    n_layers=2,                 # Number of transformer layers
    token_size=3,               # Size of image patches
    dropout_rate=0.1,           # Dropout probability
    expansion_ratio=1,          # MLP expansion ratio
    n_fusionblocks=1,          # Number of fusion blocks
    num_classes=2,              # Number of output classes
    rgb_range=255,              # RGB value range
    n_colors=3                  # Number of input channels
)
```

## Training Features

- **Automatic Dataset Balancing**: Option to balance classes by oversampling minority class
- **Learning Rate Scheduling**: Automatic learning rate reduction on validation loss plateau
- **Model Checkpointing**: Saves best model based on validation loss and accuracy
- **Training Logs**: Saves training and validation accuracy logs
- **Resume Training**: Can resume from saved checkpoints

## Project Structure

```
DAHA-Network/
├── models/
│   ├── __init__.py
│   ├── daha.py          # Main DAHANet model
│   ├── frequency_modules.py   # DADCT
│   ├── attention_modules.py   # HA transformer
│   └── fusion_modules.py      # TAF
├── utils/
│   ├── __init__.py
│   ├── common.py             # Common utility functions
│   └── data_utils.py         # Data loading utilities
├── config/
│   ├── __init__.py
│   └── config.py             # Configuration classes
├── examples/
│   ├── train.py              # Training script
│   ├── test.py               # Testing script
│   └── inference.py          # Single image inference
├── scripts/
│   ├── train.sh              # Training bash script
│   └── test.sh               # Testing bash script
├── requirements.txt
├── setup.py
└── README.md
```

## Performance Tips

1. **GPU Memory**: Use smaller batch sizes if you encounter out-of-memory errors
2. **Data Loading**: Increase `num_workers` in data loaders for faster training
3. **Model Size**: Adjust `n_feats` to balance between performance and computational cost
4. **Training Speed**: Use mixed precision training for faster training on modern GPUs

## Example Results

After testing, you'll get results like:

```
EVALUATION RESULTS
==================================================
Accuracy: 0.9456
AUC Score: 0.9823
Equal Error Rate (EER): 0.0544
EER Threshold: 0.4521

Confusion Matrix:
              Predicted
              Real  Fake
Actual Real    456    44
       Fake     56   444

Classification Report:
              precision    recall  f1-score   support
        Real       0.89      0.91      0.90       500
        Fake       0.91      0.89      0.90       500
    accuracy                           0.90      1000
   macro avg       0.90      0.90      0.90      1000
weighted avg       0.90      0.90      0.90      1000
```

## Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Citation

If you use this code in your research, please cite:

```bibtex
@article{DAHA2024,
  title={DAHA: Vision-to-Multi-Channel Transformer Network for Deepfake Detection},
  author={Your Name},
  journal={arXiv preprint},
  year={2024}
}
```

## Acknowledgments

- ResNet architecture from torchvision
- Transformer implementation inspired by Vision Transformer (ViT)
- DCT implementation based on classical image processing techniques
- Evaluation metrics implementation using scikit-learn