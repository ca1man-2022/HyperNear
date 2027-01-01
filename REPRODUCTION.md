# Reproduction and maintenance notes

## Scope and provenance

The reference is the [published ICML 2025 paper](https://proceedings.mlr.press/v267/cai25b.html), not an assumed historical training script. The old public source (`fb02ed8`) omitted data/model modules, supplied both graph structures to initialization but rebuilt the clean incidence afterward, recreated weights when evaluating split proposals, and contained a second experimental RL-style entry point with inconsistent return arity and arguments. It also used highest-degree selection and uniform random generated features in the active injection code rather than the random selection and perturbed original features described in Sec. 4.1.

- `model/UniGNN.py` and `model/HyperGCN.py`: adapted from [OneForward/UniGNN](https://github.com/OneForward/UniGNN/tree/bea1fb5e8d0858302334c0e07c0bbe2a2d731234) (MIT; license in `licenses/UniGNN-MIT.txt`). Replace external segment operators with their native PyTorch equivalents; correct device handling and singleton handling in the FastHyperGCN approximation. Keep a fixed projection within a run when reconstructing the approximation.
- `model/edgnn.py` and `model/mlp.py`: adapted from [Graph-COM/ED-HNN](https://github.com/Graph-COM/ED-HNN/tree/fea3b8f5f11c2eb7265dd4d880e7b5796eddf958) (MIT; license in `licenses/ED-HNN-MIT.txt`). The EDGNN wrapper supplies the current incidence indices and normalizes classification outputs. The HGNN implementation uses the symmetric node/edge degree formula (as in the upstream HGNN baseline) with two-stage incidence aggregation.
- Benchmark data: [malllabiisc/HyperGCN](https://github.com/malllabiisc/HyperGCN/tree/de049387d8d8c9fe6ebab83cb4b49cacfd4ed534/data), Apache 2.0. UniGNN explicitly points to this source. Use the original train/test split files without regenerating them. Classes are contiguous IDs inferred from the dataset labels. Feature rows are normalized as in the old public preparation script.

No claim is made that these are byte-for-byte the authors' historical private modules or checkpoints.

## Mapping the paper to the maintenance implementation

| Reference | Implementation |
|---|---|
| Sec. 4.1, Eq. (11) | Sample original feature rows and add Gaussian perturbations using a local seeded generator; original features are unchanged. |
| Sec. 4.1, Appendix Algorithm 1 | Select original hyperedges randomly, allocate the injected-node budget, initialize a new hyperedge containing the injected nodes. |
| Sec. 3.2, Eq. (10) | Mean aggregation within hyperedges, degree normalization, cosine feature similarity; report the mean of positive similarities as in the earlier public helper. |
| Sec. 4.2, Eqs. (13)–(14) | Use the local model's classification loss on its original training indices minus the feature-homophily penalty; compare candidates using the same frozen weights. |
| Sec. 5.1 and Appendix A.2 | Train one local clean model per split and use identical parameters for clean and augmented fixed-weight evaluations. |
| Sec. 5.3 and Tables 2–4 | Shared evaluation runner, with all eight named backbones supported. Historical configurations and reported results require independent numerical reproduction. |

## Explicit implementation choices and limitations

1. The published description combines a strict black-box setting with a pretrained agent and classification-loss optimization using labels. The corrected implementation is explicit: training labels and logits from the **local surrogate** are used, never test labels or an external target query. The default uses that same pretrained model for evaluation, as the paper describes. This is a transparent local benchmark, not evidence of a target-independent strict black-box experiment. The optional poisoning metric is a separate retraining protocol.
2. Algorithm 1's acceptance condition (line 22) appears inconsistent with maximizing the objective in Eq. (14) and the surrounding structural-update description. This revision follows the equation and accepts only an increase in the combined objective within budget. The implementation evaluates sampled split proposals rather than claiming a gradient-based exhaustive solution.
3. The paper does not provide an operational norm/scale for budget B, the precise Gaussian standard deviation, allocation rounding, or fit/checkpoint selection. Therefore the revision reports an explicit added-incidence budget (default `2 * floor(N * ir)`), perturbation standard deviation 0.01 (not claimed to be historical), and finite search cap. The requested selected-edge proportion is capped by the available injection budget using the old release's five-node allocation convention, with all remaining injected nodes distributed across the selected edges. Original incidences are preserved. Splitting never changes the number of memberships in the new edges.
4. Feature homophily is computed on the raw incidence matrices; optional singleton self-loop augmentation is applied separately and consistently for model message passing. This avoids silently measuring the preprocessing loops as injected edges.
5. Clean training uses the specified epoch count and final weights, rather than selecting the checkpoint by test accuracy. Each split uses seed `base_seed + split_offset`; results are reported across split IDs, with population standard deviation. No training or proposal selection uses test labels.
6. Historical per-backbone settings (in particular transfer models), checkpoints, metric selection, and exact attack configuration have not been recovered. Corrected results should be compared with the published table only after a complete, preregistered reproduction. No claim of exact agreement, improved effectiveness, or a resolved historical experiment is warranted simply because the code executes.

## Verification

Run `python -m unittest discover -s tests -v`. Tests cover injected-incidence authority, unchanged trained parameters and changed outputs on graph rebinding, all eight model forward/backward paths, budget and original-graph invariants, deterministic generation, candidate selection independent of test labels, Eq. (10) against dense reference, and fixed dataset split loading.

A short actual-data smoke test checks executable paths and finite outputs only. Full numerical checks are reported separately from the tests. CPU-only validation does not establish GPU parity.

### Dataset identity caveat

All 50 pinned split files were loadable, and the five publicly recovered datasets have the following dimensions (before adding singleton model-preprocessing edges):

| Dataset | Nodes | Edges | Classes | Split 1 train/test |
|---|---:|---:|---:|---:|
| Cora-CA | 2,708 | 1,072 | 7 | 140 / 2,568 |
| DBLP-CA | 41,302 | 22,363 | 6 | 1,740 / 39,562 |
| Citeseer | 3,312 | 1,079 | 6 | 138 / 3,174 |
| Cora | 2,708 | 1,579 | 7 | 140 / 2,568 |
| PubMed | 19,717 | 7,963 | 3 | 78 / 19,639 |

The public DBLP-CA counts differ from Table 5 (43,413/22,535), exactly matching an upstream version change. In [HyperGCN's October 27, 2019 revision](https://github.com/malllabiisc/HyperGCN/tree/1ff5816689fac24e04e56aeea65190274c964c55/data/coauthorship/dblp/dblp), the archived `labels.pickle` contains 43,413 labels across six classes and `hypergraph.pickle` contains 22,535 hyperedges covering nodes 0–43,412. Neither aligned features nor fixed split files are present at that revision. The [November 18, 2019 data revision](https://github.com/malllabiisc/HyperGCN/commit/370a07b86770322684e5b2c65bd3ad7caa15cb8e) replaced this with complete data and ten fixed splits (41,302/22,363), retained at the pinned public revision. These dimensions also appear in the [ED-HNN 2023 paper, Table 1](https://openreview.net/pdf?id=RiTjKoscnNd). The earlier graph/labels are genuine historical artifacts, but their matching feature matrix, exact split assignments, and use in HyperNear's historical experiments are not established. We use the complete public benchmark rather than combining incompatible versions, fabricating missing features, or altering the split files to fit published counts. Historical numerical reproduction remains unverified; fresh, independently reproducible experiments are possible with the complete public version. The older `FGA.sh` invokes an unreleased baseline script; the present revision does not claim to restore the Random/NDA/FGA comparison pipeline.
