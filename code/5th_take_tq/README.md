# 5th Take TorchQuantum

TorchQuantum rewrite of the pairwise subgraph-relation classifier.

Key differences from the PennyLane version:

- uses `torchquantum`
- batches all `(i, j)` pairs from one patient into a single `QuantumDevice(bsz=num_pairs)`
- intended for GPU execution when `--device cuda` is available

Architecture:

- each patient keeps up to `16` selected subgraphs
- each subgraph contributes `10` features
- pairwise circuit uses `10` qubits
- subgraph `i`: qubits `0..4`, encoded by `RX/RY` with two features per qubit
- subgraph `j`: qubits `5..9`, encoded the same way
- relation block uses distance-weighted `RZZ` or `CRZ`
- patient pooling supports `mean`, `attention`, `max`

Inspect:

```bash
source /home/jy6923/miniconda3/etc/profile.d/conda.sh
conda activate quantum_env
python /home/jy6923/Qgraph/code/5th_take_tq/main.py \
  --mode inspect \
  --selected-root /home/jy6923/Qgraph/results/4th/kmeans_all_patient_100 \
  --feature-source subgraph \
  --max-subgraphs 4 \
  --pooling mean \
  --relation-gate rzz \
  --device cuda
```

Train:

```bash
source /home/jy6923/miniconda3/etc/profile.d/conda.sh
conda activate quantum_env
python /home/jy6923/Qgraph/code/5th_take_tq/main.py \
  --mode train \
  --selected-root /home/jy6923/Qgraph/results/4th/kmeans_all_patient_100 \
  --feature-source subgraph \
  --max-subgraphs 16 \
  --pooling mean \
  --relation-gate rzz \
  --lr 1e-4 \
  --batch-size 1 \
  --device cuda
```
