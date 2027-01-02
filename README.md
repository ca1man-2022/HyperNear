# HyperNear

Code for [HyperNear: Unnoticeable Node Injection Attacks on Hypergraph Neural Networks](https://proceedings.mlr.press/v267/cai25b.html), ICML 2025.

![HyperNear framework](model.png)

[Supplementary material](Appendix_HyperNear.pdf)

## Installation

Use Python 3.9–3.12 in a new environment. For the tested Linux CPU setup:

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch==2.2.1 --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
pip install -r requirements.txt
python fetch_datasets.py
```

For CUDA 11.8, replace `cpu` with `cu118` in the PyTorch index URL. The revised backbone implementations use native PyTorch reductions and do not require `torch-scatter`, `torch-sparse` or PyTorch Geometric extensions.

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

HyperNear on the UniGNN backbones (`UniSAGE`, `UniGIN`, `UniGCN`, `UniGAT`), with the fixed benchmark splits:

```bash
python main.py --data cocitation --dataset cora --model-name UniGCN --add-self-loop --n-runs 10
```

Baselines:

```bash
python main.py --attack random --data cocitation --dataset cora --model-name UniGCN --add-self-loop
python main.py --attack nda --data cocitation --dataset cora --model-name UniGCN --add-self-loop
python main.py --attack fga --data cocitation --dataset cora --model-name UniGCN --add-self-loop
```

HyperNear on `HyperGCN`, `HGNN`, `EDGNN` (ED-HNN) and `UniGCNII`, with random 50/25/25 splits and per-dataset settings:

```bash
python train_NIA.py --method EDGNN --dname coauthor_dblp --n-runs 10
python train_NIA.py --method HGNN --dname cora --n-runs 10
```

`--dname` is one of `cora`, `citeseer`, `pubmed`, `coauthor_cora`, `coauthor_dblp`. Any option given on the command line replaces the built-in setting; `python main.py --help` lists all options.

- `--protocol fixed` (default) evaluates the pretrained model on the attacked hypergraph. `--protocol poisoning` also trains a new model on it.
- `--fga-level entry` (default) changes one feature value per iteration; `--fga-level node` changes whole feature rows.
- `--ir`, `--k`, `--lambda_h` and `--tau` are the injection ratio, the percentage of selected hyperedges and the homophily weight and tolerance.
- `--split-steps` bounds the number of split proposals (default: one per injected node, at least 400). `--attack-labels predicted` (default) uses the local model's predictions where the training split gives no label; `train` uses the training nodes only.
- `--device cpu` or `--device cuda --gpu 0` selects the device. With `OMP_NUM_THREADS=1` CPU runs are bitwise repeatable.
- Each run writes `result.log` to a new directory under `runs/`.

Tests:

```bash
python -m unittest discover -s tests
```

## Citation

```bibtex
@inproceedings{cai2025hypernear,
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
