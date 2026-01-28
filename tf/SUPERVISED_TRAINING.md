# Supervised Training for Leela Chess Zero

This guide explains how to train a small lc0 network from PGN game files using supervised learning.

## Quick Start

```bash
cd tf/

# Train from a PGN file
./train_supervised.sh games.pgn
```

## Prerequisites

Install the required Python packages:

```bash
pip install tensorflow python-chess pyyaml
```

Initialize the protobuf files:

```bash
./init.sh
```

## Step-by-Step Process

### 1. Obtain Training Data

Download PGN files from one of these sources:

**Lichess Elite Database** (2400+ rated players)
- https://database.lichess.org/
- Download the Elite database for high-quality human games

**CCRL** (Computer Chess Games)
- https://ccrl.chessdom.com/ccrl/4040/games.html
- High quality computer chess games, good for tactical training

**Caissabase**
- https://caissabase.co.uk/
- ~4 million human games, free download

### 2. Convert PGN to Training Data

```bash
python pgn_to_training_data.py \
    --input games.pgn \
    --output training_data/ \
    --chunk-size 10000 \
    --max-games 100000  # Optional: limit number of games
```

This creates gzip-compressed training chunks in the output directory.

### 3. Configure the Network

Edit `configs/small_supervised.yaml` or create your own config:

```yaml
name: 'my-network-32x4'
gpu: 0

dataset:
  num_chunks: 100000
  train_ratio: 0.90
  input_train: './training_data/*.gz'
  input_test: './training_data/*.gz'

training:
    batch_size: 512
    total_steps: 20000
    lr_values: [0.01, 0.001, 0.0001]
    lr_boundaries: [15000, 18000]
    path: './networks'

model:
  filters: 32
  residual_blocks: 4
  policy: 'classical'
  value: 'wdl'
```

### 4. Train the Network

```bash
python train.py \
    --cfg configs/small_supervised.yaml \
    --output networks/my_network.txt
```

### 5. Monitor Training

```bash
tensorboard --logdir leelalogs
```

Open http://localhost:6006 in your browser.

## Network Size Guidelines

| Size | Filters | Blocks | Parameters | Training Time | Use Case |
|------|---------|--------|------------|---------------|----------|
| Tiny | 16 | 2 | ~50K | Minutes | Testing |
| Small | 32 | 4 | ~200K | Hours | Quick experiments |
| Medium | 64 | 6 | ~1M | Days | Decent play |
| Large | 128 | 10 | ~5M | Weeks | Strong play |

## Configuration Options

### Model Architecture

- `filters`: Number of convolutional filters (32, 64, 128, etc.)
- `residual_blocks`: Number of residual blocks (4, 6, 10, etc.)
- `se_ratio`: Squeeze-Excitation ratio (2, 4, 8)
- `policy`: Policy head type ('classical', 'convolution', 'attention')
- `value`: Value head type ('wdl' for Win/Draw/Loss, 'classical' for scalar)

### Training Parameters

- `batch_size`: Training batch size (256, 512, 1024, 2048)
- `total_steps`: Total training steps
- `lr_values`: Learning rate schedule values
- `lr_boundaries`: Step numbers to change learning rate
- `shuffle_size`: Size of shuffle buffer for randomization

## Tips for Better Results

1. **More data is better**: Use large PGN databases for better generalization

2. **Quality over quantity**: Games from strong players (2400+) produce better networks

3. **Balance game results**: Include roughly equal wins/draws/losses

4. **Increase network size gradually**: Start small, then train larger networks

5. **Use data augmentation**: The training code automatically handles board symmetries

6. **Monitor for overfitting**: Watch the test loss in TensorBoard

## Using the Trained Network

After training, use the network with lc0:

```bash
lc0 --weights=networks/my_network.txt
```

Or convert to protobuf format for better compatibility:

```bash
# The training script outputs both .txt and .pb.gz formats
lc0 --weights=networks/my_network.pb.gz
```

## Troubleshooting

**Out of memory**: Reduce `batch_size` or `shuffle_size`

**Training too slow**: Use GPU, reduce network size, or increase batch size

**Poor results**: Get more/better data, train longer, or increase network size

**Move encoding errors**: Check that PGN is valid and well-formatted
