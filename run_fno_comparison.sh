#!/bin/bash
# Run FNO comparison after UNet comparison completes
cd /home/mchi4jw4/GitHub/pcgno
source venv/bin/activate

python -c "
import sys
sys.path.insert(0, '.')
from experiments.trainer import run_comparison

print('Running FNO comparison...')
results = run_comparison(
    data_path='data/channel/channel_dataset.npz',
    output_dir='experiments/comparison_fno',
    n_epochs=100,
    device='cpu',
    model_name='fno',
)
"
