#!/bin/bash
# scripts/train.sh - Training script for DAHA Network

# Set default parameters
TRAIN_DIR=""
VAL_DIR=""
SAVE_DIR="./checkpoints"
EPOCHS=15
BATCH_SIZE=8
LEARNING_RATE=0.0001
IMAGE_HEIGHT=224
IMAGE_WIDTH=224
N_FEATS=16
N_HEADS=4
N_LAYERS=2
TOKEN_SIZE=5

# Parse command line arguments
while [[ $# -gt 0 ]]; do
  case $1 in
    --train_dir)
      TRAIN_DIR="$2"
      shift 2
      ;;
    --val_dir)
      VAL_DIR="$2"
      shift 2
      ;;
    --save_dir)
      SAVE_DIR="$2"
      shift 2
      ;;
    --epochs)
      EPOCHS="$2"
      shift 2
      ;;
    --batch_size)
      BATCH_SIZE="$2"
      shift 2
      ;;
    --learning_rate)
      LEARNING_RATE="$2"
      shift 2
      ;;
    --help)
      echo "Usage: $0 --train_dir <path> --val_dir <path> [options]"
      echo "Options:"
      echo "  --train_dir     Training data directory (required)"
      echo "  --val_dir       Validation data directory (required)"
      echo "  --save_dir      Directory to save models (default: ./checkpoints)"
      echo "  --epochs        Number of epochs (default: 15)"
      echo "  --batch_size    Batch size (default: 8)"
      echo "  --learning_rate Learning rate (default: 0.0001)"
      exit 0
      ;;
    *)
      echo "Unknown option: $1"
      exit 1
      ;;
  esac
done

# Validate required arguments
if [ -z "$TRAIN_DIR" ] || [ -z "$VAL_DIR" ]; then
    echo "Error: --train_dir and --val_dir are required"
    echo "Use --help for usage information"
    exit 1
fi

# Check if directories exist
if [ ! -d "$TRAIN_DIR" ]; then
    echo "Error: Training directory does not exist: $TRAIN_DIR"
    exit 1
fi

if [ ! -d "$VAL_DIR" ]; then
    echo "Error: Validation directory does not exist: $VAL_DIR"
    exit 1
fi

# Create save directory if it doesn't exist
mkdir -p "$SAVE_DIR"

# Run training
echo "Starting DAHA Network Training"
echo "================================"
echo "Training directory: $TRAIN_DIR"
echo "Validation directory: $VAL_DIR"
echo "Save directory: $SAVE_DIR"
echo "Epochs: $EPOCHS"
echo "Batch size: $BATCH_SIZE"
echo "Learning rate: $LEARNING_RATE"
echo "================================"

python examples/train.py \
    --train_dir "$TRAIN_DIR" \
    --val_dir "$VAL_DIR" \
    --save_dir "$SAVE_DIR" \
    --epochs $EPOCHS \
    --batch_size $BATCH_SIZE \
    --learning_rate $LEARNING_RATE \
    --image_size $IMAGE_HEIGHT $IMAGE_WIDTH \
    --n_feats $N_FEATS \
    --n_heads $N_HEADS \
    --n_layers $N_LAYERS \
    --token_size $TOKEN_SIZE \
    --balance_dataset

echo "Training completed!"

---
