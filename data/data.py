"""Load the HyperGCN benchmark datasets and their fixed splits (trusted upstream pickle files only)."""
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
    number = 1 if getattr(args, "split_scheme", "fixed") == "random" else args.split
    splits = read(f"splits/{number}.pickle")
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


def random_split(n, train_prop, valid_prop, seed):
    """Random train/validation/test partition, the protocol of ED-HNN's train.py."""
    order = np.random.default_rng(seed).permutation(n)
    a, b = int(n * train_prop), int(n * train_prop) + int(n * valid_prop)
    return order[:a], order[a:b], order[b:]


def development_fold(train, labels, fold, split, folds=5):
    """Carve a class-stratified validation fold out of one official training split.

    Attack parameters are chosen on these folds only; official test nodes are never
    returned. The partition depends on the split number alone.
    """
    if not 1 <= fold <= folds:
        raise ValueError(f"fold must be in 1..{folds}")
    rng = np.random.default_rng(10_000 + split)
    assignment = np.empty(len(train), dtype=int)
    offset = 0
    for c in np.unique(labels[train]):
        where = rng.permutation(np.flatnonzero(labels[train] == c))
        assignment[where] = (np.arange(len(where)) + offset) % folds
        offset += len(where)
    return train[assignment != fold - 1], train[assignment == fold - 1]
