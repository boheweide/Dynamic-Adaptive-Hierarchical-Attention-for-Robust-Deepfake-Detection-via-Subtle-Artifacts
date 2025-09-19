"""
Training script for DAHA Network.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
import os
import time
import argparse
from sklearn.metrics import precision_score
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


def load_dataset(data_dir, balance_dataset=True):
    """
    Load dataset from directory structure.

    Args:
        data_dir: Root directory containing Real and Fake folders
        balance_dataset: Whether to balance the dataset by oversampling

    Returns:
        List of (file_path, label) tuples
    """
    samples = []
    real_count = 0
    fake_count = 0

    # Count samples
    real_dir = os.path.join(data_dir, "Real")
    fake_dir = os.path.join(data_dir, "Fake")

    if os.path.exists(real_dir):
        real_count = len([f for f in os.listdir(real_dir)
                          if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    if os.path.exists(fake_dir):
        fake_count = len([f for f in os.listdir(fake_dir)
                          if f.lower().endswith(('.png', '.jpg', '.jpeg'))])

    print(f"Real samples: {real_count}, Fake samples: {fake_count}")

    # Load samples
    for root, dirs, files in os.walk(data_dir):
        for file in files:
            if not file.lower().endswith(('.png', '.jpg', '.jpeg')):
                continue

            label = 1 if 'Real' in root else 0
            sample_path = os.path.join(root, file)
            samples.append((sample_path, label))

    # Balance dataset if needed
    if balance_dataset and real_count > 0 and fake_count > 0:
        if real_count < fake_count:
            # Oversample real samples
            oversampling_factor = fake_count // real_count
            balanced_samples = []

            for sample_path, label in samples:
                balanced_samples.append((sample_path, label))
                if label == 1:  # Real sample
                    for _ in range(oversampling_factor):
                        balanced_samples.append((sample_path, label))

            samples = balanced_samples
            print(f"Balanced dataset - Real: {real_count * (oversampling_factor + 1)}, "
                  f"Fake: {fake_count}")

    return samples


def get_data_transforms(image_size):
    """Get data transformation pipeline."""
    return transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])


def calculate_accuracy(outputs, labels):
    """Calculate accuracy from model outputs."""
    _, predicted = torch.max(outputs, 1)
    correct = (predicted == labels).sum().item()
    total = labels.size(0)
    return correct / total


def calculate_precision(outputs, labels):
    """Calculate precision from model outputs."""
    _, predicted = torch.max(outputs, 1)
    return precision_score(labels.cpu().numpy(), predicted.cpu().numpy(),
                           average='binary', zero_division=1)


def train_epoch(model, device, train_loader, optimizer, criterion, epoch, total_epochs):
    """Train for one epoch."""
    model.train()
    running_loss = 0.0
    running_accuracy = 0.0
    start_time = time.time()

    for i, (inputs, labels) in enumerate(train_loader):
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        step_accuracy = calculate_accuracy(outputs, labels)
        running_accuracy += step_accuracy

        if (i + 1) % 10 == 0:
            print(f'Step [{i + 1}/{len(train_loader)}], '
                  f'Loss: {loss.item():.4f}, Accuracy: {step_accuracy:.4f}')

    epoch_loss = running_loss / len(train_loader)
    epoch_accuracy = running_accuracy / len(train_loader)
    elapsed_time = time.time() - start_time

    print(f'Epoch [{epoch + 1}/{total_epochs}], Loss: {epoch_loss:.4f}, '
          f'Accuracy: {epoch_accuracy:.4f}, Time: {elapsed_time:.2f}s')

    return epoch_loss, epoch_accuracy


def validate_epoch(model, device, val_loader, criterion):
    """Validate for one epoch."""
    model.eval()
    val_loss = 0.0
    val_accuracy = 0.0

    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            val_loss += loss.item()
            val_accuracy += calculate_accuracy(outputs, labels)

    val_loss /= len(val_loader)
    val_accuracy /= len(val_loader)

    return val_loss, val_accuracy


def main():
    parser = argparse.ArgumentParser(description='Train DAHA Network')
    parser.add_argument('--train_dir', type=str, required=True,
                        help='Training data directory')
    parser.add_argument('--val_dir', type=str, required=True,
                        help='Validation data directory')
    parser.add_argument('--save_dir', type=str, default='./checkpoints',
                        help='Directory to save models')
    parser.add_argument('--epochs', type=int, default=15,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=8,
                        help='Batch size for training')
    parser.add_argument('--learning_rate', type=float, default=0.0001,
                        help='Learning rate')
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
    parser.add_argument('--balance_dataset', action='store_true',
                        help='Balance dataset by oversampling minority class')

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

    # Load datasets
    print("Loading training dataset...")
    train_samples = load_dataset(args.train_dir, args.balance_dataset)
    print("Loading validation dataset...")
    val_samples = load_dataset(args.val_dir, balance_dataset=False)

    # Create data transforms
    transform = get_data_transforms(tuple(args.image_size))

    # Create datasets and dataloaders
    train_dataset = DeepFakeDataset(train_samples, transform=transform)
    val_dataset = DeepFakeDataset(val_samples, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    # Create model
    model = DAHANet(config).to(device)
    print(f"Model created with {sum(p.numel() for p in model.parameters())} parameters")

    # Setup training
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)

    # Create save directory
    os.makedirs(args.save_dir, exist_ok=True)

    # Training loop
    best_val_loss = float('inf')
    best_val_acc = 0.0

    # Open log files
    train_acc_file = open(os.path.join(args.save_dir, 'train_accuracy.txt'), 'w')
    val_acc_file = open(os.path.join(args.save_dir, 'val_accuracy.txt'), 'w')

    for epoch in range(args.epochs):
        print(f'\nEpoch {epoch + 1}/{args.epochs}')

        # Training phase
        train_loss, train_accuracy = train_epoch(
            model, device, train_loader, optimizer, criterion, epoch, args.epochs
        )

        # Validation phase
        val_loss, val_accuracy = validate_epoch(model, device, val_loader, criterion)

        print(f'Validation Loss: {val_loss:.4f}, Validation Accuracy: {val_accuracy:.4f}')
        print(f"Current Learning Rate: {optimizer.param_groups[0]['lr']:.8f}")

        # Learning rate scheduling
        if val_loss >= best_val_loss:
            new_lr = optimizer.param_groups[0]['lr'] * 0.1
            if new_lr >= 1e-8:  # Prevent learning rate from becoming too small
                print(f"Reducing learning rate to {new_lr:.8f}")
                for param_group in optimizer.param_groups:
                    param_group['lr'] = new_lr

        # Save logs
        train_acc_file.write(f'Epoch {epoch + 1}: {train_accuracy:.4f}\n')
        val_acc_file.write(f'Epoch {epoch + 1}: {val_accuracy:.4f}\n')

        # Save model for each epoch
        model_filename = os.path.join(args.save_dir, f'model_epoch_{epoch + 1}.pth')
        torch.save(model.state_dict(), model_filename)
        print(f'Model saved for epoch {epoch + 1}!')

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), os.path.join(args.save_dir, 'best_model_loss.pth'))
            print('Best model (loss) saved!')

        if val_accuracy > best_val_acc:
            best_val_acc = val_accuracy
            torch.save(model.state_dict(), os.path.join(args.save_dir, 'best_model_acc.pth'))
            print('Best model (accuracy) saved!')

    # Close log files
    train_acc_file.close()
    val_acc_file.close()

    print('Training complete!')
    print(f'Best validation loss: {best_val_loss:.4f}')
    print(f'Best validation accuracy: {best_val_acc:.4f}')


if __name__ == "__main__":
    main()