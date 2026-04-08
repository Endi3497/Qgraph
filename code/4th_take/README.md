# Selected Subgraphs

`select_subgraphs.py` clusters per-root subtree embeddings and exports one medoid-centered `h`-hop subgraph per selected cluster.

It supports two modes:

- `--cluster-scope global`: one shared k-means across all patients
- `--cluster-scope patient`: separate k-means inside each patient

Output layout:

```text
/home/jy6923/Qgraph/results/4th/kmeans_all_patient/<PATIENT_ID>/Subgraph_cluster001.csv
/home/jy6923/Qgraph/results/4th/kmeans_all_patient/<PATIENT_ID>/Subgraph_cluster002.csv
...
```

Each `Subgraph*.csv` contains:

- selection metadata such as cluster id, cluster size, medoid row index, hop distance
- `raw_*` columns copied from the raw patch CSV
- `subtree_h*_*` columns copied from the graph-feature CSV
- optional graph extras such as `graph_degree`

Example:

```bash
source /home/jy6923/miniconda3/etc/profile.d/conda.sh
conda activate quantum_env
python /home/jy6923/Qgraph/code/4th/select_subgraphs.py \
  --cluster-scope global \
  --k 8 \
  --overwrite
```
