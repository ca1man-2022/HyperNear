"""Random, NDA and FGA baselines (Sec. 5.1).

q = int(N * ir) is the number of nodes HyperNear injects. Random injects q nodes, NDA
changes q feature rows and FGA runs q iterations (level entry: one feature value each)
or changes q rows (level node). Changes have the scale --perturbation-std of Eq. (11).
"""
import numpy as np
import scipy.sparse as sp
import torch
from torch.nn import functional as F
from prepare import forward_model


def random_injection(raw, X, args, rng):
    """Inject nodes with random features, each paired with one random original node."""
    n, q = raw.shape[0], int(raw.shape[0] * args.ir)
    target = rng.choice(n, size=q, replace=False)
    if args.random_features == "normalized":
        # Uniform features on the scale of a real row (row sum 1 for normalised data).
        values = torch.as_tensor(rng.random((q, X.shape[1])), dtype=X.dtype, device=X.device)
        features = values / values.sum(1, keepdim=True).clamp_min(1e-12) * X.sum(1).mean()
    else:
        features = torch.as_tensor(rng.normal(0, args.perturbation_std, (q, X.shape[1])), dtype=X.dtype, device=X.device)
    rows = np.concatenate([target, n + np.arange(q)])
    pairs = sp.csr_matrix((np.ones(2 * q, dtype=np.float32), (rows, np.tile(np.arange(q), 2))), shape=(n + q, q))
    original = sp.vstack([raw, sp.csr_matrix((q, raw.shape[1]), dtype=np.float32)], format="csr")
    return torch.cat([X, features]), sp.hstack([original, pairs], format="csr"), dict(injected_nodes=q, modified_nodes=0)


def node_degree_attack(raw, X, args, rng):
    """Perturb the features of the nodes with the smallest degrees; ties are broken at random."""
    q = int(raw.shape[0] * args.ir)
    degree = np.asarray(raw.sum(1)).ravel()
    chosen = np.lexsort((rng.random(len(degree)), degree))[:q]
    new_X = X.clone()
    noise = rng.normal(0, args.perturbation_std, (q, X.shape[1]))
    new_X[torch.as_tensor(chosen, device=X.device)] += torch.as_tensor(noise, dtype=X.dtype, device=X.device)
    return new_X, raw.copy(), dict(injected_nodes=0, modified_nodes=q)


def _feature_gradient(model, X, Y, train_idx):
    X = X.clone().requires_grad_(True)
    return torch.autograd.grad(F.nll_loss(forward_model(model, X)[train_idx], Y[train_idx]), X)[0]


def _fga_entries(model, raw, X, Y, train_idx, args, q):
    new_X, free = X.clone(), torch.ones_like(X, dtype=torch.bool)
    model.eval()
    for _ in range(q):
        gradient = _feature_gradient(model, new_X, Y, train_idx)
        node, feature = divmod(int(gradient.abs().masked_fill(~free, -1).argmax()), X.shape[1])
        new_X[node, feature] += args.perturbation_std * gradient[node, feature].sign()
        free[node, feature] = False
    return new_X, raw.copy(), dict(injected_nodes=0, modified_nodes=int((~free).any(1).sum()), modified_entries=q)


def fast_gradient_attack(model, raw, X, Y, train_idx, args):
    """Iteratively perturb the nodes whose features have the largest absolute gradient.

    The gradient is that of the local model's loss on its training labels. model must
    be bound to the clean hypergraph. Level node: int(N * ir) nodes, each changed once by
    std * sign(gradient). Level entry: int(N * ir) iterations, each changing the single
    feature value with the largest absolute gradient by the same amount.
    """
    q = int(raw.shape[0] * args.ir)
    if args.fga_level == "entry":
        return _fga_entries(model, raw, X, Y, train_idx, args, q)
    new_X, free = X.clone(), torch.ones(X.shape[0], dtype=torch.bool, device=X.device)
    model.eval()
    for count in [len(part) for part in np.array_split(np.arange(q), args.fga_steps) if len(part)]:
        gradient = _feature_gradient(model, new_X, Y, train_idx)
        strength = gradient.abs().sum(1).masked_fill(~free, -1)
        chosen = strength.topk(count).indices
        new_X[chosen] += args.perturbation_std * gradient[chosen].sign()
        free[chosen] = False
    return new_X, raw.copy(), dict(injected_nodes=0, modified_nodes=q)
