# 4th Take

Pairwise subgraph-relation classifier:

- input: selected subgraphs per slide
- subgraph feature: `raw` or `subgraph`
- pairwise quantum circuit: `10` qubits
- encoding:
  `subgraph i` uses qubits `0..4` with `RX(feature_1), RY(feature_2)` style two-feature-per-qubit encoding
  `subgraph j` uses qubits `5..9` the same way
- relation: distance-derived weight inside `IsingZZ` or `CRZ`
- patient aggregation: `mean`, `max`, or `attention`
- classifier: MLP

Default data roots:

- selected subgraphs: `/home/jy6923/Qgraph/results/4th/kmeans_all_patient`
- split csv: `/home/jy6923/Qgraph/label/breast/internal/taskG/Profiled ER/Profiled ER_split_5fold_fold0.csv`

Inspect one slide:

```bash
source /home/jy6923/miniconda3/etc/profile.d/conda.sh
conda activate quantum_env
python /home/jy6923/Qgraph/code/4th_take/main.py \
  --mode inspect \
  --selected-root /home/jy6923/Qgraph/results/4th/kmeans_all_patient_100 \
  --inspect-split train \
  --inspect-slides 1 \
  --max-subgraphs 16 \
  --pooling mean \
  --relation-gate isingzz
```

Train:

```bash
source /home/jy6923/miniconda3/etc/profile.d/conda.sh
conda activate quantum_env
python /home/jy6923/Qgraph/code/4th_take/main.py \
  --mode train \
  --selected-root /home/jy6923/Qgraph/results/4th/kmeans_all_patient_100 \
  --feature-source subgraph \
  --max-subgraphs 16 \
  --pooling mean \
  --relation-gate isingzz \
  --epochs 30 \
  --batch-size 1 \
  --lr 1e-4
```
