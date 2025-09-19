#!/bin/bash
# scripts/test.sh - Testing script for DAHA Network

# Set default parameters
TEST_DIR=""
MODEL_PATH=""
SAVE_DIR=""
BATCH_SIZE=8
IMAGE_HEIGHT=224
IMAGE_WIDTH=224
N_FEATS=16
N_HEADS=4
N_LAYERS=2
TOKEN_SIZE=5

# Parse command line arguments
while [[ $# -gt 0 ]]; do
  case $1 in
    --test_dir)
      TEST_DIR="$2"
      shift 2
      ;;
    --model_path)
      MODEL_PATH="$2"
      shift 2
      ;;
    --save_dir)
      SAVE_DIR="$2"
      shift 2
      ;;
    --batch_size)
      BATCH_SIZE="$2"
      shift 2
      ;;
    --help)
      echo "Usage: $0 --test_dir <path> --model_path <path> [options]"
      echo "Options:"
      echo "  --test_dir      Test data directory (required)"
      echo "  --model_path    Path to trained model weights (required)"
      echo "  --save_dir      Directory to save results (optional)"
      echo "  --batch_size    Batch size (default: 8)"
      exit 0
      ;;
    *)
      echo "Unknown option: $1"
      exit 1
      ;;
  esac
done

# Validate required arguments
if [ -z "$TEST_DIR" ] || [ -z "$MODEL_PATH" ]; then
    echo "Error: --test_dir and --model_path are required"
    echo "Use --help for usage information"
    exit 1
fi

# Check if directories and files exist
if [ ! -d "$TEST_DIR" ]; then
    echo "Error: Test directory does not exist: $TEST_DIR"
    exit 1
fi

if [ ! -f "$MODEL_PATH" ]; then
    echo "Error: Model file does not exist: $MODEL_PATH"
    exit 1
fi

# Create save directory if specified
if [ ! -z "$SAVE_DIR" ]; then
    mkdir -p "$SAVE_DIR"
fi

# Run testing
echo "Starting DAHA Network Testing"
echo "==============================="
echo "Test directory: $TEST_DIR"
echo "Model path: $MODEL_PATH"
echo "Save directory: ${SAVE_DIR:-'Not specified'}"
echo "Batch size: $BATCH_SIZE"
echo "==============================="

if [ ! -z "$SAVE_DIR" ]; then
    python examples/test.py \
        --test_dir "$TEST_DIR" \
        --model_path "$MODEL_PATH" \
        --save_dir "$SAVE_DIR" \
        --batch_size $BATCH_SIZE \
        --image_size $IMAGE_HEIGHT $IMAGE_WIDTH \
        --n_feats $N_FEATS \
        --n_heads $N_HEADS \
        --n_layers $N_LAYERS \
        --token_size $TOKEN_SIZE
else
    python examples/test.py \
        --test_dir "$TEST_DIR" \
        --model_path "$MODEL_PATH" \
        --batch_size $BATCH_SIZE \
        --image_size $IMAGE_HEIGHT $IMAGE_WIDTH \
        --n_feats $N_FEATS \
        --n_heads $N_HEADS \
        --n_layers $N_LAYERS \
        --token_size $TOKEN_SIZE
fi

echo "Testing completed!"