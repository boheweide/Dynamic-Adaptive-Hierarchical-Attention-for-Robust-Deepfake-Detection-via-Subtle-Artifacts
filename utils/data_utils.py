"""
Data utilities for V2MCT Network.
"""

import os
import random
from torch.utils.data import Dataset
from PIL import Image
import torch
from torchvision import transforms


class DeepFakeDataset(Dataset):
    """Dataset class for deepfake detection."""

    def __init__(self, data_dir, split='train', transform=None, balance_dataset=True):
        """
        Initialize dataset.

        Args:
            data_dir: Root directory containing data
            split: Dataset split ('train', 'val', 'test')
            transform: Image transformations to apply
            balance_dataset: Whether to balance classes by oversampling
        """
        self.data_dir = data_dir
        self.split = split
        self.transform = transform
        self.samples = self._load_samples(balance_dataset)

    def _load_samples(self, balance_dataset):
        """Load samples from directory structure."""
        split_dir = os.path.join(self.data_dir, self.split)
        if not os.path.exists(split_dir):
            raise FileNotFoundError(f"Split directory not found: {split_dir}")

        samples = []
        real_count = 0
        fake_count = 0

        # Load samples
        for root, dirs, files in os.walk(split_dir):
            for file in files:
                if not file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    continue

                # Determine label from directory structure
                label = 1 if 'real' in root.lower() else 0
                sample_path = os.path.join(root, file)
                samples.append((sample_path, label))

                if label == 1:
                    real_count += 1
                else:
                    fake_count += 1

        print(f"{self.split} dataset - Real: {real_count}, Fake: {fake_count}")

        # Balance dataset for training
        if balance_dataset and self.split == 'train' and real_count > 0 and fake_count > 0:
            samples = self._balance_samples(samples, real_count, fake_count)

        return samples

    def _balance_samples(self, samples, real_count, fake_count):
        """Balance dataset by oversampling minority class."""
        if real_count == fake_count:
            return samples

        balanced_samples = []
        minority_class = 1 if real_count < fake_count else 0
        majority_count = max(real_count, fake_count)
        minority_count = min(real_count, fake_count)

        if minority_count == 0:
            return samples

        oversampling_factor = majority_count // minority_count

        for sample_path, label in samples:
            balanced_samples.append((sample_path, label))

            # Oversample minority class
            if label == minority_class:
                for _ in range(oversampling_factor - 1):
                    balanced_samples.append((sample_path, label))

        # Add remaining samples to reach exact balance
        minority_samples = [(path, label) for path, label in samples if label == minority_class]
        remaining_needed = majority_count - minority_count * oversampling_factor

        if remaining_needed > 0 and minority_samples:
            additional_samples = random.choices(minority_samples, k=remaining_needed)
            balanced_samples.extend(additional_samples)

        final_real = sum(1 for _, label in balanced_samples if label == 1)
        final_fake = sum(1 for _, label in balanced_samples if label == 0)

        print(f"Balanced {self.split} dataset - Real: {final_real}, Fake: {final_fake}")
        return balanced_samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample_path, label = self.samples[idx]

        try:
            image = Image.open(sample_path).convert('RGB')
        except Exception as e:
            print(f"Error loading image {sample_path}: {e}")
            # Return a black image as fallback
            image = Image.new('RGB', (224, 224), color='black')

        if self.transform:
            image = self.transform(image)

        return image, label


def get_transforms(image_size, split='train'):
    """
    Get data transforms for different splits.

    Args:
        image_size: Target image size (height, width)
        split: Dataset split ('train', 'val', 'test')

    Returns:
        Composed transforms
    """
    if split == 'train':
        # Training transforms with augmentation
        transform = transforms.Compose([
            transforms.Resize((int(image_size[0] * 1.1), int(image_size[1] * 1.1))),
            transforms.RandomCrop(image_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        # Validation/Test transforms without augmentation
        transform = transforms.Compose([
            transforms.Resize(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    return transform


def create_data_loaders(data_dir, config, batch_size=8, num_workers=4):
    """
    Create data loaders for train, validation, and test splits.

    Args:
        data_dir: Root directory containing train/val/test folders
        config: Model configuration object
        batch_size: Batch size for data loading
        num_workers: Number of worker processes for data loading

    Returns:
        Dictionary containing train, val, and test data loaders
    """
    from torch.utils.data import DataLoader

    data_loaders = {}

    # Create transforms
    train_transform = get_transforms(config.image_size, 'train')
    val_test_transform = get_transforms(config.image_size, 'val')

    # Create datasets
    splits = ['train', 'val', 'test']
    for split in splits:
        split_dir = os.path.join(data_dir, split)
        if os.path.exists(split_dir):
            dataset = DeepFakeDataset(
                data_dir=data_dir,
                split=split,
                transform=train_transform if split == 'train' else val_test_transform,
                balance_dataset=(split == 'train')
            )

            shuffle = (split == 'train')
            data_loaders[split] = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=shuffle,
                num_workers=num_workers,
                pin_memory=torch.cuda.is_available()
            )

            print(f"{split.capitalize()} dataset: {len(dataset)} samples")

    return data_loaders


def verify_dataset_structure(data_dir):
    """
    Verify that the dataset has the expected structure.

    Args:
        data_dir: Root directory to verify

    Returns:
        Boolean indicating if structure is valid
    """
    expected_structure = {
        'train': ['Real', 'Fake'],
        'val': ['Real', 'Fake'],
        'test': ['Real', 'Fake']
    }

    valid = True

    for split, classes in expected_structure.items():
        split_dir = os.path.join(data_dir, split)

        if not os.path.exists(split_dir):
            print(f"Warning: {split} directory not found: {split_dir}")
            continue

        for class_name in classes:
            class_dir = os.path.join(split_dir, class_name)
            if not os.path.exists(class_dir):
                print(f"Warning: {class_name} directory not found in {split}: {class_dir}")
                valid = False
            else:
                # Count files
                files = [f for f in os.listdir(class_dir)
                         if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
                print(f"{split}/{class_name}: {len(files)} images")

    return valid


def get_class_weights(dataset):
    """
    Calculate class weights for handling imbalanced datasets.

    Args:
        dataset: Dataset object

    Returns:
        Tensor of class weights
    """
    labels = [label for _, label in dataset.samples]
    class_counts = torch.bincount(torch.tensor(labels))
    total_samples = len(labels)

    # Calculate weights inversely proportional to class frequency
    class_weights = total_samples / (len(class_counts) * class_counts.float())

    return class_weights