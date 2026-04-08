# Third Take

Patch-aware hybrid quantum-classical baseline for variable-length cell sets.

## Structure

For each slide:

1. Each patch CSV is treated as a variable-length set of cell graph features.
2. A shared MLP is applied to every cell in the patch.
3. Gated attention pooling compresses the variable number of cells into one patch vector.
4. The patch vector is projected to 10 dimensions and fed into a trainable quantum circuit:
   - `AngleEmbedding(rotation="Y")`
   - `StronglyEntanglingLayers`
   - measurements: all `Z_i` and all pairwise `Z_i Z_j`
5. Patch embeddings are pooled again with gated attention to get a slide embedding.
6. An MLP classifier predicts the slide label.

This avoids mean pooling directly over all cells while still supporting variable numbers of cells per patch.

## Files

- `data.py`: variable-length patch loader
- `model.py`: shared MLP, gated attention pooling, trainable quantum encoder, classifier
- `main.py`: inspect and training entrypoint

## Example

```bash
source /home/jy6923/miniconda3/etc/profile.d/conda.sh
conda activate quantum_env
python /home/jy6923/Qgraph/code/third_take/main.py \
  --mode train \
  --epochs 50 \
  --batch-size 1 \
  --lr 1e-4 \
  --entangling-layers 2 \
  --cell-hidden-dim 64 \
  --hidden-size1 128 \
  --hidden-size2 64 \
  --max-patches-per-slide 16 \
  --max-cells-per-patch 64 \
  --cpu-threads 4 \
  --cpu-interops 1
```

Quick inspection:

```bash
source /home/jy6923/miniconda3/etc/profile.d/conda.sh
conda activate quantum_env
python /home/jy6923/Qgraph/code/third_take/main.py \
  --mode inspect \
  --inspect-split train \
  --inspect-slides 1 \
  --max-patches-per-slide 4 \
  --max-cells-per-patch 8
```
