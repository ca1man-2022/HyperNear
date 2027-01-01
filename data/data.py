"""Load the fixed HyperGCN splits used by UniGNN (trusted upstream pickle files only)."""
from pathlib import Path
import pickle
import numpy as np
import scipy.sparse as sp

DATASETS = {"coauthorship": {"cora", "dblp"}, "cocitation": {"cora", "citeseer", "pubmed"}}


def load(args):
    if args.dataset not in DATASETS.get(args.data, set()):
        raise ValueError(f"Unsupported dataset: {args.data}/{args.dataset}")
    root = Path(args.data_root) / args.data / args.dataset
    def read(name):
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}; run python fetch_datasets.py or set --data-root")
        with path.open("rb") as f:
            return pickle.load(f)
    features = sp.csr_matrix(read("features.pickle"), dtype=np.float32)
    labels = np.asarray(read("labels.pickle")).reshape(-1)
    classes, labels = np.unique(labels, return_inverse=True)
    graph = read("hypergraph.pickle")
    splits = read(f"splits/{args.split}.pickle")
    train, test = (np.asarray(splits[key], dtype=np.int64).reshape(-1) for key in ("train", "test"))
    n = features.shape[0]
    if len(labels) != n or not len(train) or not len(test):
        raise ValueError("Invalid labels or empty split")
    for ids in (train, test):
        if ids.min() < 0 or ids.max() >= n or len(np.unique(ids)) != len(ids):
            raise ValueError("Invalid dataset split")
    if np.intersect1d(train, test).size:
        raise ValueError("Train and test overlap")
    return {"features": features, "labels": np.eye(len(classes), dtype=np.int32)[labels],
            "hypergraph": graph, "n": n}, train, test
