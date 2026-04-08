# Second Take

이 디렉터리에는 각 세포를 루트로 하는 `h`-hop subtree 스타일 임베딩을 만드는 스크립트가 들어 있습니다.

## 구현 가정

사용자 식에서 `N(v_i)`와 `w_{i,j}` 정의가 명시되어 있지 않아, 현재 코드는 아래를 기본 가정으로 둡니다.

- 그래프 범위: 각 patch 내부의 세포들만 연결
- 이웃 정의: `x, y` 좌표 기반 `k=30` nearest neighbors
- 엣지 가중치: Gaussian kernel, `w_{i,j} = exp(-alpha * d(v_i, v_j)^2)`, 기본 `alpha = 0.01`
- 대칭화: `i -> j`, `j -> i`를 합친 undirected kNN graph
- 정규화: 각 노드의 outgoing edge weight row-normalization

이 가정은 `compute_subtree_embeddings.py`의 CLI 옵션으로 바꿀 수 있게 되어 있습니다.

## 수식과의 대응

초기화:

`x_i^(0) = node_feature_i`

업데이트:

`x_i^(k) = x_i^(k-1) + sum_j w_ij x_j^(k-1)`

코드는 patch graph 전체에 대해 아래를 반복합니다.

`X^(k) = X^(k-1) + W X^(k-1)`

이 선형 업데이트에서는 `h`번 반복 후의 루트 임베딩이 루트 기준 `h`-hop subtree 계산과 동일합니다.

## 사용 피처

- `cell_type`
- `area`
- `ecc`
- `solidity`
- `aspect`
- `entropy`
- `CV`
- `clump_count`
- `clump_density`
- `clump_dominance`

이 스크립트는 preprocessed CSV가 이미 `0~1` 기준으로 정규화되어 있다고 가정하고 그대로 propagation에 사용합니다.

## 기본 실행 예시

```bash
source /home/jy6923/miniconda3/etc/profile.d/conda.sh
conda activate quantum_env
python /home/jy6923/Qgraph/code/second_take/compute_subtree_embeddings.py \
  --input-root "/home/jy6923/Qgraph/data/breast/internal/preprocessed/16patch" \
  --output-root "/home/jy6923/Qgraph/data/breast/internal/KNN30_gaussian/16patch" \
  --depth-h 2 \
  --num-neighbors 30 \
  --weight-mode gaussian \
  --alpha 0.01 \
  --save-subtree-size
```

## 출력

입력 디렉터리 구조를 그대로 복제해서 patch CSV를 저장합니다.

- 기본: `subtree_h{h}_<feature>` 컬럼 추가
- `--save-all-depths`: `subtree_h0_*`부터 `subtree_hh_*`까지 모두 저장
- `--save-subtree-size`: 각 cell의 `h`-hop subtree 크기 저장

또한 output root에는 실행 설정이 기록된 `embedding_metadata.json`이 생성됩니다.

## QEKME Classifier

그래프 과정을 거쳐 나온 `subtree_h{h}_*` 10개 피처를 각 cell row의 입력으로 사용해,
환자(슬라이드) 단위 QEKME 특징 벡터를 만든 뒤 MLP로 분류할 수 있습니다.

구성은 아래와 같습니다.

- 큐비트 수: 10
- 입력 정규화: `z = clip(x_h / 2^h, 0, 1)`
- 각도 매핑: `theta = pi * z`
- 인코딩: `AngleEmbedding(theta, rotation="Y")`
- 인코딩 후 회로: 고정 파라미터 `StronglyEntanglingLayers`
- 측정:
  - 단일 기대값 `⟨Z_i⟩` 10개
  - 모든 쌍 상관관계 `⟨Z_i Z_j⟩` 45개
- 한 row당 출력 차원: 55
- 환자 단위 집계: 모든 row의 55차원 벡터를 산술 평균
- 고전 분류기: 55차원 입력 MLP

코드는 아래 파일에 있습니다.

- [qekme_data.py](/home/jy6923/Qgraph/code/second_take/qekme_data.py)
- [qekme_model.py](/home/jy6923/Qgraph/code/second_take/qekme_model.py)
- [main.py](/home/jy6923/Qgraph/code/second_take/main.py)

### 1. 환자별 55차원 QEKME feature 미리 계산

양자 회로 부분은 학습 파라미터가 없으므로, 먼저 환자별 mean embedding을 캐시해두는 것이 가장 효율적입니다.

```bash
source /home/jy6923/miniconda3/etc/profile.d/conda.sh
conda activate quantum_env
python /home/jy6923/Qgraph/code/second_take/main.py \
  --mode precompute \
  --feature-root "/home/jy6923/Qgraph/data/breast/internal/KNN30_gaussian/16patch" \
  --feature-prefix subtree_h2_ \
  --entangling-layers 1
```

### 2. 캐시된 55차원 feature로 MLP 학습

```bash
source /home/jy6923/miniconda3/etc/profile.d/conda.sh
conda activate quantum_env
python /home/jy6923/Qgraph/code/second_take/main.py \
  --mode train \
  --cache-path /home/jy6923/Qgraph/results/second_take/internal/cache/qekme_fold0_subtree_h2_ent1.pt \
  --epochs 30 \
  --batch-size 32
```

### 3. 구조 확인

```bash
source /home/jy6923/miniconda3/etc/profile.d/conda.sh
conda activate quantum_env
python /home/jy6923/Qgraph/code/second_take/main.py \
  --mode inspect \
  --inspect-split train \
  --inspect-slides 1
```
