#!/bin/bash
#
# Supervised Training Script for Leela Chess Zero
#
# This script provides a quick way to train a small lc0 network from PGN files.
#
# Usage:
#   ./train_supervised.sh <pgn_file>
#
# Example:
#   ./train_supervised.sh games.pgn
#
# The script will:
# 1. Convert the PGN file to training data
# 2. Train a small neural network
# 3. Output the trained network to ./networks/
#

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${GREEN}=== Leela Chess Zero Supervised Training ===${NC}"
echo ""

# Check arguments
if [ $# -lt 1 ]; then
    echo -e "${YELLOW}Usage: $0 <pgn_file> [config_file]${NC}"
    echo ""
    echo "Arguments:"
    echo "  pgn_file    - Path to PGN file with games"
    echo "  config_file - Optional: Path to YAML config (default: configs/small_supervised.yaml)"
    echo ""
    echo "Example:"
    echo "  $0 lichess_elite_2024.pgn"
    echo "  $0 games.pgn configs/custom.yaml"
    exit 1
fi

PGN_FILE="$1"
CONFIG_FILE="${2:-configs/small_supervised.yaml}"

# Check if PGN file exists
if [ ! -f "$PGN_FILE" ]; then
    echo -e "${RED}Error: PGN file not found: $PGN_FILE${NC}"
    exit 1
fi

# Check if config exists
if [ ! -f "$CONFIG_FILE" ]; then
    echo -e "${RED}Error: Config file not found: $CONFIG_FILE${NC}"
    exit 1
fi

echo "PGN file:    $PGN_FILE"
echo "Config:      $CONFIG_FILE"
echo ""

# Step 1: Check dependencies
echo -e "${YELLOW}Step 1: Checking dependencies...${NC}"

# Check for python-chess
if ! python3 -c "import chess" 2>/dev/null; then
    echo -e "${YELLOW}Installing python-chess...${NC}"
    pip install python-chess
fi

# Check for tensorflow
if ! python3 -c "import tensorflow" 2>/dev/null; then
    echo -e "${RED}Error: TensorFlow not installed. Please install it:${NC}"
    echo "  pip install tensorflow"
    exit 1
fi

# Check for pyyaml
if ! python3 -c "import yaml" 2>/dev/null; then
    echo -e "${YELLOW}Installing PyYAML...${NC}"
    pip install pyyaml
fi

echo -e "${GREEN}Dependencies OK${NC}"
echo ""

# Step 2: Initialize protobuf (if needed)
echo -e "${YELLOW}Step 2: Initializing protobuf...${NC}"
if [ ! -f "proto/net_pb2.py" ]; then
    ./init.sh
fi
echo -e "${GREEN}Protobuf OK${NC}"
echo ""

# Step 3: Convert PGN to training data
TRAINING_DATA_DIR="./training_data"
echo -e "${YELLOW}Step 3: Converting PGN to training data...${NC}"
echo "Output directory: $TRAINING_DATA_DIR"

python3 pgn_to_training_data.py \
    --input "$PGN_FILE" \
    --output "$TRAINING_DATA_DIR" \
    --chunk-size 10000

echo -e "${GREEN}Conversion complete${NC}"
echo ""

# Step 4: Update config with correct paths
echo -e "${YELLOW}Step 4: Preparing configuration...${NC}"

# Create a temporary config with absolute paths
TEMP_CONFIG=$(mktemp)
cat "$CONFIG_FILE" | sed "s|input_train:.*|input_train: '$SCRIPT_DIR/training_data/*.gz'|" \
                   | sed "s|input_test:.*|input_test: '$SCRIPT_DIR/training_data/*.gz'|" \
                   | sed "s|input:.*|input: '$SCRIPT_DIR/training_data/*.gz'|" \
                   | sed "s|path:.*networks.*|path: '$SCRIPT_DIR/networks'|" \
                   > "$TEMP_CONFIG"

mkdir -p "$SCRIPT_DIR/networks"
echo -e "${GREEN}Configuration ready${NC}"
echo ""

# Step 5: Run training
echo -e "${YELLOW}Step 5: Starting training...${NC}"
echo "This may take a while. You can monitor progress with TensorBoard:"
echo "  tensorboard --logdir leelalogs"
echo ""

python3 train.py \
    --cfg "$TEMP_CONFIG" \
    --output "$SCRIPT_DIR/networks/supervised_network.txt"

# Cleanup
rm -f "$TEMP_CONFIG"

echo ""
echo -e "${GREEN}=== Training Complete ===${NC}"
echo ""
echo "Trained network saved to: $SCRIPT_DIR/networks/"
echo ""
echo "To use with lc0:"
echo "  lc0 --weights=$SCRIPT_DIR/networks/supervised_network.txt"
echo ""
