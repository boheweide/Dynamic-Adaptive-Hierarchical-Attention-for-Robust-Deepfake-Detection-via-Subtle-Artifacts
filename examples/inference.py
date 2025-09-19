"""
Simple inference example for DAHA Network.
A lightweight version for quick predictions.
"""

import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import sys
import os
import argparse

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import DAHANet
from config import Config


def predict_image(model_path, image_path, device=None):
    """
    Predict a single image.

    Args:
        model_path: Path to trained model
        image_path: Path to image file
        device: Device to use (auto-detected if None)

    Returns:
        Dictionary with prediction results
    """
    # Setup device
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Create configuration (adjust these if your model was trained with different settings)
    config = Config(
        image_size=(224, 224),
        n_feats=16,  # Match your training configuration
        n_heads=4,
        n_layers=2,
        token_size=5,
        num_classes=2
    )

    # Load model
    model = DAHANet(config).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # Prepare image transformation
    transform = transforms.Compose([
        transforms.Resize(config.image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Load and preprocess image
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(device)

    # Predict
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = F.softmax(outputs, dim=1)
        predicted_class = torch.argmax(probabilities, dim=1)
        confidence = probabilities.max().item()

    # Prepare results
    class_names = ['Fake', 'Real']
    result = {
        'predicted_class': predicted_class.item(),
        'predicted_label': class_names[predicted_class.item()],
        'confidence': confidence,
        'probabilities': {
            'Fake': probabilities[0][0].item(),
            'Real': probabilities[0][1].item()
        }
    }

    return result


def main():
    parser = argparse.ArgumentParser(description='Simple DAHA Inference')
    parser.add_argument('--model', type=str, required=True,
                       help='Path to trained model (.pth file)')
    parser.add_argument('--image', type=str, required=True,
                       help='Path to image file')
    parser.add_argument('--show_probs', action='store_true',
                       help='Show class probabilities')

    args = parser.parse_args()

    # Check if files exist
    if not os.path.exists(args.model):
        print(f"Error: Model file not found: {args.model}")
        return

    if not os.path.exists(args.image):
        print(f"Error: Image file not found: {args.image}")
        return

    # Predict
    print("Loading model and making prediction...")
    try:
        result = predict_image(args.model, args.image)

        # Display results
        print("\n" + "="*50)
        print("PREDICTION RESULTS")
        print("="*50)
        print(f"Image: {args.image}")
        print(f"Prediction: {result['predicted_label']}")
        print(f"Confidence: {result['confidence']:.4f}")

        if args.show_probs:
            print("\nClass Probabilities:")
            for class_name, prob in result['probabilities'].items():
                print(f"  {class_name}: {prob:.4f}")

        # Interpretation
        print("\nInterpretation:")
        if result['predicted_label'] == 'Fake':
            print("⚠️  This image appears to be FAKE/MANIPULATED")
        else:
            print("✅ This image appears to be REAL/AUTHENTIC")

        if result['confidence'] < 0.7:
            print("⚡ Low confidence - result may be uncertain")
        elif result['confidence'] > 0.95:
            print("🎯 High confidence prediction")

    except Exception as e:
        print(f"Error during prediction: {e}")
        print("Make sure your model and image files are valid.")


if __name__ == "__main__":
    main()