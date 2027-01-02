"""Run HyperNear and the baseline attacks on the public hypergraph benchmarks."""
import copy
import datetime
import hashlib
import json
from pathlib import Path
import random
import numpy as np
import scipy.sparse as sp
import torch
from torch.nn import functional as F
import config
from baselines import fast_gradient_attack, node_degree_attack, random_injection
from data import data
from logger import get_logger
from NIA import HypergraphAttack
from prepare import (accuracy, fetch_data, incidence, model_incidence, initialise,
                     bind_structure, forward_model, compute_homophily, homophily_loss, SplitHomophily)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_clean(model, optimizer, X, Y, train_idx, epochs, valid_idx=None):
    """Fit for a fixed number of epochs. With a validation set, keep its best epoch."""
    best, state = -1., None
    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        loss = F.nll_loss(forward_model(model, X)[train_idx], Y[train_idx])
        loss.backward()
        optimizer.step()
        if valid_idx is not None:
            score = evaluate(model, X, Y, valid_idx)
            if score > best:
                best, state = score, copy.deepcopy(model.state_dict())
    if state is not None:
        model.load_state_dict(state)
    model.eval()


@torch.no_grad()
def evaluate(model, X, Y, ids):
    model.eval()
    return accuracy(forward_model(model, X)[ids], Y[ids])


def attack_labels(model, raw, X, Y, train_idx, args):
    """Nodes and labels of the classification loss of the attacker, who has no labels
    outside the training split: there the local model's clean predictions replace them."""
    if args.attack_labels == "train":
        return train_idx, Y[train_idx]
    bind_structure(model, model_incidence(raw, args), X)
    model.eval()
    with torch.no_grad():
        labels = forward_model(model, X).argmax(1)
    labels[train_idx] = Y[train_idx]
    return torch.arange(raw.shape[0], device=labels.device), labels


def graph_score(model, X, H, ids, labels, hom, clean_hom, args):
    """Eq. (14) for the local model on the nodes ids."""
    bind_structure(model, model_incidence(H, args), X)
    model.eval()
    with torch.no_grad():
        classification = F.nll_loss(forward_model(model, X)[ids], labels).item()
    return classification - args.lambda_h * homophily_loss(clean_hom, hom, args.tau)


def fingerprint(model):
    """Hash of every parameter and buffer, used to prove the victim is not modified."""
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def build_attack(args, model, X, Y, raw, train_idx):
    """Algorithm 1 against a frozen local model. Sees features, incidence and the
    labels of train_idx only. Returns the attacked features, the initial and final
    incidences and a report."""
    clean_hom = compute_homophily(raw, X)
    ids, labels = attack_labels(model, raw, X, Y, train_idx, args)
    attack = HypergraphAttack(raw, X, seed=args.seed)
    requested = int(raw.shape[1] * args.k / 100)
    if args.k > 0 and raw.shape[1] > 0:
        requested = max(requested, 1)  # only affects small synthetic graphs
    new_X, H, _, _ = attack.inject_nodes(requested, args.ir, nodes_per_hyperedge=args.nodes_per_hyperedge,
        perturbation_std=args.perturbation_std, budget=args.budget,
        connect_original=args.injected_edge == "paper")
    initial = H
    homophily = SplitHomophily(attack.original_edges, attack.injected_edges, new_X)
    hom = homophily.mean(homophily.values)
    current = graph_score(model, new_X, H, ids, labels, hom, clean_hom, args)
    report = dict(homophily_before=clean_hom, homophily_initial=hom, initial_objective=current,
                  requested_hyperedges=requested, **attack.info)
    edges, accepted, rejected, proposals = attack.injected_edges, 0, 0, 0
    steps = max(400, attack.info["injected_nodes"]) if args.split_steps is None else args.split_steps
    for _ in range(steps):
        proposal = attack.random_split_hyperedge(edges)
        if proposal is None:
            break
        proposals += 1
        candidate = sp.hstack([attack.original_edges, proposal], format="csr")
        values = homophily.split(proposal, attack.split_columns)
        candidate_hom = homophily.mean(values)
        score = graph_score(model, new_X, candidate, ids, labels, candidate_hom, clean_hom, args)
        # Eq. (14) is maximised, so a split is kept only if it raises the objective.
        # Splits preserve memberships, so the budget cannot be exceeded here.
        if score > current:
            H, edges, current, hom, homophily.values = candidate, proposal, score, candidate_hom, values
            accepted, rejected = accepted + 1, 0
        else:
            rejected += 1
            if args.split_patience and rejected >= args.split_patience:
                break
    report.update(homophily_after=hom, final_objective=current, split_proposals=proposals, accepted_splits=accepted,
                  added_incidences=int(H.nnz - raw.nnz), incidence_budget=args.budget)
    return new_X, initial, H, report


def build_baseline(args, model, X, Y, raw, train_idx):
    rng = np.random.default_rng(args.seed)
    if args.attack == "random":
        new_X, H, report = random_injection(raw, X, args, rng)
    elif args.attack == "nda":
        new_X, H, report = node_degree_attack(raw, X, args, rng)
    else:
        new_X, H, report = fast_gradient_attack(model, raw, X, Y, train_idx, args)
    return new_X, None, H, dict(homophily_before=compute_homophily(raw, X), homophily_after=compute_homophily(H, new_X),
                                added_incidences=int(H.nnz - raw.nnz), **report)


def run_experiment(args, X, Y, G, train_idx, test_idx, logger=None, clean_model=None, valid_idx=None):
    raw = incidence(G, X.shape[0])
    if clean_model is None:
        clean_model, optimizer, _, _ = initialise(X, Y, G, args)
        train_clean(clean_model, optimizer, X, Y, train_idx, args.epochs, valid_idx)
    bind_structure(clean_model, model_incidence(raw, args), X)
    clean_model.requires_grad_(False)
    clean_acc = evaluate(clean_model, X, Y, test_idx)
    weights = fingerprint(clean_model)
    build = build_attack if args.attack == "hypernear" else build_baseline
    new_X, initial, H, report = build(args, clean_model, X, Y, raw, train_idx)
    # Fixed protocol, Eq. (5): the victim keeps the parameters fitted on the clean graph.
    metrics = dict(attack=args.attack, clean_accuracy=clean_acc)
    if initial is not None:  # HyperNear before the structural updates
        bind_structure(clean_model, model_incidence(initial, args), new_X)
        metrics["initial_accuracy"] = evaluate(clean_model, new_X, Y, test_idx)
    bind_structure(clean_model, model_incidence(H, args), new_X)
    metrics["fixed_accuracy"] = evaluate(clean_model, new_X, Y, test_idx)
    if fingerprint(clean_model) != weights:
        raise RuntimeError("The pretrained victim changed during the attack")
    metrics.update(report, model_sha256=weights)
    if args.protocol == "poisoning":
        # Separate protocol: a new victim is fitted from scratch on the final graph.
        seed_all(args.seed)
        poisoned, po, _, _ = initialise(X, Y, G, args, new_X, model_incidence(H, args))
        train_clean(poisoned, po, new_X, Y, train_idx, args.epochs, valid_idx)
        metrics["poisoning_accuracy"] = evaluate(poisoned, new_X, Y, test_idx)
    if logger:
        logger.info(json.dumps(metrics))
    return metrics, H, new_X, clean_model


def main(argv=None, transfer=False):
    args = config.parse(argv, transfer=transfer)
    if args.device is None:
        args.device = "cuda" if args.gpu >= 0 and torch.cuda.is_available() else "cpu"
    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable; use --device cpu")
        args.device = f"cuda:{max(args.gpu, 0)}"
    device = torch.device(args.device)
    timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    directory = Path(args.out_dir) / f"{args.model_name}_{args.data}_{args.dataset}" / timestamp
    directory.mkdir(parents=True, exist_ok=False)
    logger = get_logger(str(directory), directory / "result.log", not args.nostdout)
    logger.info(str(args))
    base_seed, start_split = args.seed, args.split
    X, Y, G = fetch_data(args)
    summaries = []
    for offset in range(args.n_runs):
        args.split = start_split + offset
        args.seed = base_seed + offset
        seed_all(args.seed)
        dataset, train, test = data.load(args)
        if args.dev_fold:  # parameter selection: the official test nodes are dropped here
            train, test = data.development_fold(train, dataset["labels"].argmax(1), args.dev_fold, args.split)
        valid = None
        if args.split_scheme == "random":
            train, valid, test = data.random_split(dataset["n"], args.train_prop, args.valid_prop, args.seed)
            valid = torch.as_tensor(valid, device=device, dtype=torch.long)
        train = torch.as_tensor(train, device=device, dtype=torch.long)
        test = torch.as_tensor(test, device=device, dtype=torch.long)
        logger.info(f"Split {args.split}, seed {args.seed}, accuracy on {'development fold' if args.dev_fold else args.split_scheme + ' test split'}")
        metrics, _, _, _ = run_experiment(args, X, Y, G, train, test, logger, valid_idx=valid)
        summaries.append(dict(split=args.split, seed=args.seed, dev_fold=args.dev_fold, **metrics))
    keys = ("clean_accuracy", "initial_accuracy", "fixed_accuracy", "poisoning_accuracy")
    summary = {k: {"mean": float(np.mean([r[k] for r in summaries])),
                   "std": float(np.std([r[k] for r in summaries]))}
               for k in keys if k in summaries[0]}
    logger.info(json.dumps(summary))
    return summary


if __name__ == "__main__":
    main()
