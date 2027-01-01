# HyperNear

Code for [HyperNear: Unnoticeable Node Injection Attacks on Hypergraph Neural Networks](https://proceedings.mlr.press/v267/cai25b.html), ICML 2025.

![HyperNear framework](model.png)

[Supplementary material](Appendix_HyperNear.pdf)

## Reproduction status

This maintenance revision addresses the missing modules in [#1](https://github.com/ca1man-2022/HyperNear/issues/1) and the model/structure concerns in [#2](https://github.com/ca1man-2022/HyperNear/issues/2). It restores an executable, inspectable benchmark pipeline; it is **not** a verified reproduction of the historical numerical results in Tables 2–4. See [reproduction notes](REPRODUCTION.md) for the protocol, ambiguities in the published description, and upstream provenance.

The original public revision remains available at [fb02ed8](https://github.com/ca1man-2022/HyperNear/commit/fb02ed8). Please report differences with the repository revision, environment, dataset split, and complete command.

## Installation

Use Python 3.9–3.12 in a new environment. For the tested Linux CPU setup:

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch==2.2.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python fetch_datasets.py
```

For CUDA 11.8, install PyTorch 2.2.1 from the corresponding official index instead (`https://download.pytorch.org/whl/cu118`). The revised backbone implementations use native PyTorch reductions and do not require `torch-scatter`, `torch-sparse` or PyTorch Geometric extensions.

The data script fetches the five preprocessed HyperGCN/UniGNN benchmark datasets and their ten original train/test splits from a pinned public upstream commit. Alternatively, supply the upstream `data/` directory via `--data-root`. Expected structure:

```
datasets/
  cocitation/{cora,citeseer,pubmed}/
    features.pickle
    labels.pickle
    hypergraph.pickle
    splits/{1,...,10}.pickle
  coauthorship/{cora,dblp}/ (same structure)
```

Only load pickle files from a trusted source. Dataset files are not copied into this repository; the download retains the upstream license and source revision.

## Train and evaluate

The original public command is supported:

```bash
python main.py --data cocitation --dataset cora --model-name UniGCN --add-self-loop --n-runs 5
```

All eight paper backbone names are supported. The transfer entry point uses the same experiment runner:

```bash
python train_NIA.py --method EDGNN --dname coauthor_dblp --All_num_layers 1 --MLP_num_layers 0 --MLP2_num_layers 0 --MLP3_num_layers 1 --Classifier_num_layers 2 --MLP_hidden 128 --Classifier_hidden 96 --aggregate mean --restart_alpha 0.0 --lr 0.001 --wd 0 --epochs 200 --n-runs 5
python train_NIA.py --method HGNN --HCHA_symdegnorm --n-runs 5
python train_NIA.py --method UniGCNII --n-runs 5
python train_NIA.py --method HyperGCN --n-runs 5
```

Model names: UniSAGE, UniGIN, UniGCN, UniGAT, UniGCNII, HyperGCN, HGNN, EDGNN (ED-HNN). Use `--device cpu` for CPU validation, or `--gpu 0 --device cuda` for GPU. `--data-root`, `--split`, and `--n-runs` select the fixed benchmark files. If both legacy `--runs` and `--n-runs` are supplied, the latter wins.

- The default `--protocol fixed` trains the local pretrained model on the clean graph once per split, then compares its unchanged weights on the candidate/final graph. The attack objective uses training labels only.
- `--protocol poisoning` additionally trains a fresh victim on the finalized graph using only the original training nodes. This separate metric must not be conflated with fixed-weight evaluation.
- `--seed 4202 --ir 0.05 --k 10 --lambda_h 0.1 --tau 0.1` retain the paper's stated defaults. `--perturbation-std`, `--budget`, and `--split-steps` expose reconstruction choices; see the notes before using results for a scientific comparison.
- Output includes clean, initialized, and final accuracy, feature homophily, training-split objective, injection counts, incidence budget and accepted split count, stored in a new timestamped `result.log` and `results.json`. Run directories are never deleted automatically.

For a quick check:

```bash
python -m unittest discover -s tests -v
python main.py --data cocitation --dataset cora --model-name UniGCN --add-self-loop --n-runs 1 --epochs 2 --split-steps 2 --device cpu
```

## Citation

```bibtex
@inproceedings{pmlr-v267-cai25b,
  title     = {HyperNear: Unnoticeable Node Injection Attacks on Hypergraph Neural Networks},
  author    = {Cai, Tingyi and Jiang, Yunliang and Li, Ming and Bai, Lu and Huang, Changqin and Wang, Yi},
  booktitle = {Proceedings of the 42nd International Conference on Machine Learning},
  pages     = {6193--6210},
  year      = {2025},
  volume    = {267},
  series    = {Proceedings of Machine Learning Research},
  publisher = {PMLR},
  url       = {https://proceedings.mlr.press/v267/cai25b.html}
}
```
