"""Run HyperNear robustness experiments on the fixed public dataset splits."""
import datetime
import json
from pathlib import Path
import random
import numpy as np
import scipy.sparse as sp
import torch
from torch.nn import functional as F
import config
from data import data
from logger import get_logger
from NIA import HypergraphAttack
from prepare import (accuracy, fetch_data, incidence, model_incidence, initialise,
                     bind_structure, forward_model, compute_homophily, homophily_loss)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_clean(model, optimizer, X, Y, train_idx, epochs):
    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        loss = F.nll_loss(forward_model(model, X)[train_idx], Y[train_idx])
        loss.backward()
        optimizer.step()
    model.eval()


@torch.no_grad()
def evaluate(model, X, Y, ids):
    model.eval()
    return accuracy(forward_model(model, X)[ids], Y[ids])


def graph_score(model, X, H, Y, train_idx, clean_hom, args):
    # Only the local model and training split enter the candidate objective.
    bind_structure(model, model_incidence(H, args), X)
    model.eval()
    with torch.no_grad():
        classification = F.nll_loss(forward_model(model, X)[train_idx], Y[train_idx]).item()
    hom = compute_homophily(H, X)
    return classification - args.lambda_h * homophily_loss(clean_hom, hom, args.tau), hom


def run_experiment(args, X, Y, G, train_idx, test_idx, logger=None):
    raw = incidence(G, X.shape[0])
    clean_model, optimizer, _, _ = initialise(X, Y, G, args)
    train_clean(clean_model, optimizer, X, Y, train_idx, args.epochs)
    clean_acc = evaluate(clean_model, X, Y, test_idx)
    clean_hom = compute_homophily(raw, X)
    attack = HypergraphAttack(raw, X, seed=args.seed)
    k = int(raw.shape[1] * args.k / 100)
    if args.k > 0 and raw.shape[1] > 0:
        k = max(k, 1)  # only affects small synthetic graphs
    budget = args.budget if args.budget is not None else 2 * int(raw.shape[0] * args.ir)
    new_X, H, selected, injected = attack.inject_nodes(k, args.ir,
        perturbation_std=args.perturbation_std, budget=budget)
    # The same pretrained model is rebound to every candidate. No optimizer step
    # or target/test label participates in comparing proposals.
    clean_model.requires_grad_(False)
    current_score, current_hom = graph_score(clean_model, new_X, H, Y, train_idx, clean_hom, args)
    init_score = current_score
    init_acc = evaluate(clean_model, new_X, Y, test_idx)
    accepted, rejected = 0, 0
    accepted_edges = attack.injected_edges
    for _ in range(args.split_steps):
        candidate_edges = attack.random_split_hyperedge(accepted_edges)
        if candidate_edges is None:
            break
        candidate = sp.hstack([attack.original_edges, candidate_edges], format="csr")
        candidate_score, candidate_hom = graph_score(clean_model, new_X, candidate, Y, train_idx, clean_hom, args)
        # Eq. (14) maximizes the objective; reject a non-increasing split.
        # All proposals replace memberships; by construction nnz is unchanged.
        within_budget = candidate.nnz - raw.nnz <= budget
        if within_budget and candidate_score > current_score:
            H, accepted_edges = candidate, candidate_edges
            current_score, current_hom = candidate_score, candidate_hom
            accepted += 1
            rejected = 0
        else:
            rejected += 1
            if rejected >= 2:
                break
    bind_structure(clean_model, model_incidence(H, args), new_X)
    final_acc = evaluate(clean_model, new_X, Y, test_idx)
    metrics = dict(clean_accuracy=clean_acc, initial_accuracy=init_acc, fixed_accuracy=final_acc,
                   homophily_before=clean_hom, homophily_after=current_hom,
                   initial_objective=init_score, final_objective=current_score,
                   injected_nodes=len(injected), selected_hyperedges=selected,
                   added_incidences=int(H.nnz-raw.nnz), incidence_budget=budget, accepted_splits=accepted)
    if args.protocol == "poisoning":
        # Separately report a new trained victim, never compare random model
        # initializations as attack scores.
        seed_all(args.seed)
        poisoned, po, _, _ = initialise(X, Y, G, args, new_X, model_incidence(H, args))
        train_clean(poisoned, po, new_X, Y, train_idx, args.epochs)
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
        _, train, test = data.load(args)
        train = torch.as_tensor(train, device=device, dtype=torch.long)
        test = torch.as_tensor(test, device=device, dtype=torch.long)
        logger.info(f"Split {args.split}, seed {args.seed}")
        metrics, _, _, _ = run_experiment(args, X, Y, G, train, test, logger)
        summaries.append(dict(split=args.split, seed=args.seed, **metrics))
    keys = ("clean_accuracy", "initial_accuracy", "fixed_accuracy", "poisoning_accuracy")
    summary = {k: {"mean": float(np.mean([r[k] for r in summaries])),
                   "std": float(np.std([r[k] for r in summaries]))}
               for k in keys if k in summaries[0]}
    logger.info(json.dumps(summary))
    (directory / "results.json").write_text(json.dumps({"runs": summaries, "aggregate": summary}, indent=2))
    return summary


if __name__ == "__main__":
    main()
