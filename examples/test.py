"""
Testing script for DAHA Network.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
import os
import argparse
import numpy as np
from sklearn.metrics import (
    roc_auc_score, roc_curve, confusion_matrix,
    classification_report, precision_recall_curve
)
import matplotlib.pyplot as plt
import sys

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import DAHANet
from config import Config


class DeepFakeDataset(Dataset):
    """Custom dataset for deepfake detection."""

    def __init__(self, samples, transform=None):
        """
        Initialize dataset.

        Args:
            samples: List of (file_path, label) tuples
            transform: Image transformations to apply
        """
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample_path, label = self.samples[idx]
        image = Image.open(sample_path).convert('RGB')

        if self.transform:
            image = self.transform(image)

        return image, label


def load_test_dataset(data_dir):
    """
    Load test dataset from directory structure.

    Args:
        data_dir: Root directory containing Real and Fake folders

    Returns:
        List of (file_path, label) tuples
    """
    samples = []
    real_count = 0
    fake_count = 0

    for root, dirs, files in os.walk(data_dir):
        for file in files:
            if not file.lower().endswith(('.png', '.jpg', '.jpeg')):
                continue

            label = 1 if 'Real' in root else 0
            sample_path = os.path.join(root, file)
            samples.append((sample_path, label))

            if label == 1:
                real_count += 1
            else:
                fake_count += 1

    print(f"Test dataset - Real samples: {real_count}, Fake samples: {fake_count}")
    return samples


def get_data_transforms(image_size):
    """Get data transformation pipeline."""
    return transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])


def calculate_eer(y_true, y_scores):
    """Calculate Equal Error Rate (EER)."""
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    fnr = 1 - tpr

    # Find the point where FPR and FNR are closest
    eer_idx = np.nanargmin(np.abs(fpr - fnr))
    eer = fpr[eer_idx]
    eer_threshold = thresholds[eer_idx]

    return eer, eer_threshold


def plot_roc_curve(y_true, y_scores, save_path=None):
    """Plot ROC curve."""
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    auc_score = roc_auc_score(y_true, y_scores)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {auc_score:.4f})')
    plt.plot([0, 1], [0, 1], 'k--', label='Random')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend()
    plt.grid(True)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"ROC curve saved to {save_path}")
    else:
        plt.show()

    plt.close()


def plot_precision_recall_curve(y_true, y_scores, save_path=None):
    """Plot Precision-Recall curve."""
    precision, recall, _ = precision_recall_curve(y_true, y_scores)

    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, label='Precision-Recall Curve')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend()
    plt.grid(True)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Precision-Recall curve saved to {save_path}")
    else:
        plt.show()

    plt.close()


def evaluate_model(model, device, data_loader, save_dir=None):
    """
    Evaluate model performance.

    Args:
        model: Trained model
        device: Device to run evaluation on
        data_loader: Test data loader
        save_dir: Directory to save plots and results

    Returns:
        Dictionary containing evaluation metrics
    """
    model.eval()
    all_labels = []
    all_probs = []
    all_predictions = []
    correct = 0
    total = 0

    print("Evaluating model...")
    with torch.no_grad():
        for i, (inputs, labels) in enumerate(data_loader):
            inputs, labels = inputs.to(device), labels.to(device)

            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1)[:, 1]  # Probability of class 1 (fake)
            _, predicted = torch.max(outputs, 1)

            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            all_predictions.extend(predicted.cpu().numpy())

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            if (i + 1) % 10 == 0:
                print(f"Processed {i + 1}/{len(data_loader)} batches")

    # Calculate metrics
    accuracy = correct / total
    auc_score = roc_auc_score(all_labels, all_probs)
    eer, eer_threshold = calculate_eer(all_labels, all_probs)

    # Confusion matrix
    cm = confusion_matrix(all_labels, all_predictions)

    # Classification report
    class_report = classification_report(
        all_labels, all_predictions,
        target_names=['Real', 'Fake'],
        output_dict=True
    )

    results = {
        'accuracy': accuracy,
        'auc': auc_score,
        'eer': eer,
        'eer_threshold': eer_threshold,
        'confusion_matrix': cm,
        'classification_report': class_report,
        'labels': all_labels,
        'probs': all_probs,
        'predictions': all_predictions
    }

    # Print results
    print("\n" + "=" * 50)
    print("EVALUATION RESULTS")
    print("=" * 50)
    print(f"Accuracy: {accuracy:.4f}")
    print(f"AUC Score: {auc_score:.4f}")
    print(f"Equal Error Rate (EER): {eer:.4f}")
    print(f"EER Threshold: {eer_threshold:.4f}")
    print("\nConfusion Matrix:")
    print("              Predicted")
    print("              Real  Fake")
    print(f"Actual Real   {cm[1][1]:4d}  {cm[1][0]:4d}")
    print(f"       Fake   {cm[0][1]:4d}  {cm[0][0]:4d}")
    print("\nClassification Report:")
    print(classification_report(all_labels, all_predictions, target_names=['Real', 'Fake']))

    # Save results and plots if save_dir is provided
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

        # Save metrics to file
        with open(os.path.join(save_dir, 'test_results.txt'), 'w') as f:
            f.write("DAHA Network Test Results\n")
            f.write("=" * 30 + "\n")
            f.write(f"Accuracy: {accuracy:.4f}\n")
            f.write(f"AUC Score: {auc_score:.4f}\n")
            f.write(f"Equal Error Rate (EER): {eer:.4f}\n")
            f.write(f"EER Threshold: {eer_threshold:.4f}\n")
            f.write("\nConfusion Matrix:\n")
            f.write("              Predicted\n")
            f.write("              Real  Fake\n")
            f.write(f"Actual Real   {cm[1][1]:4d}  {cm[1][0]:4d}\n")
            f.write(f"       Fake   {cm[0][1]:4d}  {cm[0][0]:4d}\n")
            f.write("\nClassification Report:\n")
            f.write(classification_report(all_labels, all_predictions, target_names=['Real', 'Fake']))

        # Plot and save curves
        plot_roc_curve(all_labels, all_probs,
                       os.path.join(save_dir, 'roc_curve.png'))
        plot_precision_recall_curve(all_labels, all_probs,
                                    os.path.join(save_dir, 'precision_recall_curve.png'))

    return results


def main():
    parser = argparse.ArgumentParser(description='Test DAHA Network')
    parser.add_argument('--test_dir', type=str, required=True,
                        help='Test data directory')
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to trained model weights')
    parser.add_argument('--save_dir', type=str, default=None,
                        help='Directory to save test results and plots')
    parser.add_argument('--batch_size', type=int, default=8,
                        help='Batch size for testing')
    parser.add_argument('--image_size', type=int, nargs=2, default=[224, 224],
                        help='Input image size (height width)')
    parser.add_argument('--n_feats', type=int, default=16,
                        help='Number of feature channels')
    parser.add_argument('--n_heads', type=int, default=4,
                        help='Number of attention heads')
    parser.add_argument('--n_layers', type=int, default=2,
                        help='Number of transformer layers')
    parser.add_argument('--token_size', type=int, default=5,
                        help='Token size for image patches')

    args = parser.parse_args()

    # Clear GPU cache
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Create configuration
    config = Config(
        image_size=tuple(args.image_size),
        n_feats=args.n_feats,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        token_size=args.token_size,
        num_classes=2,
        dropout_rate=0.1,
        expansion_ratio=4,
        n_fusionblocks=1
    )

    # Load test dataset
    print("Loading test dataset...")
    test_samples = load_test_dataset(args.test_dir)

    # Create data transform
    transform = get_data_transforms(tuple(args.image_size))

    # Create dataset and dataloader
    test_dataset = DeepFakeDataset(test_samples, transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    # Create and load model
    model = DAHANet(config).to(device)

    if not os.path.exists(args.model_path):
        raise FileNotFoundError(f"Model weights not found: {args.model_path}")

    print(f"Loading model weights from {args.model_path}")
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    print(f"Model loaded with {sum(p.numel() for p in model.parameters())} parameters")

    # Evaluate model
    results = evaluate_model(model, device, test_loader, args.save_dir)

    print("\nEvaluation completed successfully!")
    if args.save_dir:
        print(f"Results saved to {args.save_dir}")


if __name__ == "__main__":
    main()