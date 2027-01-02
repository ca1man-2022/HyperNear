"""Dataset, incidence, model, and homophily helpers for HyperNear."""
import copy
from types import SimpleNamespace
import numpy as np
import scipy.sparse as sp
import torch
from torch.nn import functional as F
from model import UniGNN, UniGCNII, HyperGCN, EquivSetGNN, HGNN
from model.HyperGCN import Laplacian
from model.ops import scatter


def accuracy(logits, labels):
    return 100 * logits.argmax(1).eq(labels).float().mean().item()


def normalise(matrix):
    matrix = sp.csr_matrix(matrix, dtype=np.float32)
    degrees = np.asarray(matrix.sum(axis=1)).ravel()
    inv = np.divide(1., degrees, out=np.zeros_like(degrees), where=degrees != 0)
    return sp.diags(inv) @ matrix


def fetch_data(args):
    from data import data
    dataset, _, _ = data.load(args)
    features = dataset["features"] if args.raw_features else normalise(dataset["features"])
    X = torch.as_tensor(features.toarray(), dtype=torch.float32, device=args.device)
    Y = torch.as_tensor(dataset["labels"].argmax(1), dtype=torch.long, device=args.device)
    return X, Y, dataset["hypergraph"]


def incidence(G, n):
    rows, cols = [], []
    for col, nodes in enumerate(G.values()):
        unique = sorted(set(nodes))
        rows.extend(unique)
        cols.extend([col] * len(unique))
    return sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n, len(G)))


def as_incidence(H):
    if isinstance(H, torch.Tensor):
        H = H.detach().cpu().numpy()
    H = sp.csr_matrix(H, dtype=np.float32, copy=True)
    H.sum_duplicates()
    H.eliminate_zeros()
    if not np.all(H.data == 1):
        raise ValueError("Incidence entries must be binary")
    return H


def self_loops(H):
    """Add one singleton hyperedge per node not already in a singleton."""
    H = as_incidence(H)
    csc = H.tocsc()
    singles = np.flatnonzero(np.diff(csc.indptr) == 1)
    existing = csc.indices[csc.indptr[singles]]
    missing = np.setdiff1d(np.arange(H.shape[0]), existing)
    loops = sp.csr_matrix((np.ones(len(missing), dtype=np.float32), (missing, np.arange(len(missing)))),
                          shape=(H.shape[0], len(missing)))
    return sp.hstack([H, loops], format="csr")


def model_incidence(H, args):
    return self_loops(H) if args.add_self_loop else as_incidence(H)


def to_edge_dict(H):
    H = H.tocsc()
    return {i: H.indices[H.indptr[i]:H.indptr[i+1]].tolist() for i in range(H.shape[1])
            if H.indptr[i+1] > H.indptr[i]}


def topology(H, X, args):
    H = as_incidence(H)
    if H.shape[0] != X.shape[0]:
        raise ValueError(f"Incidence has {H.shape[0]} rows, features have {X.shape[0]}")
    # Drop empty columns only in message passing; the raw incidence remains unchanged.
    H = H[:, np.asarray(H.getnnz(axis=0)).ravel() > 0]
    row, col = H.nonzero()
    V = torch.as_tensor(row, dtype=torch.long, device=X.device)
    E = torch.as_tensor(col, dtype=torch.long, device=X.device)
    dv = torch.as_tensor(np.asarray(H.sum(1)).ravel(), device=X.device, dtype=X.dtype).unsqueeze(1)
    de = scatter(dv[V], E, dim_size=H.shape[1], reduce=args.first_aggregate)
    args.degV = torch.where(dv > 0, dv.clamp_min(1).rsqrt(), torch.ones_like(dv))
    args.degE = torch.where(de > 0, de.clamp_min(1).rsqrt(), torch.zeros_like(de))
    args.degE2 = torch.as_tensor(np.asarray(H.sum(0)).ravel(), device=X.device, dtype=X.dtype).reciprocal().unsqueeze(1)
    return H, V, E, dv


def bind_structure(model, H, X):
    """Change graph tensors only. Never instantiate/reset trainable parameters."""
    a = model._hypernear_args
    H, V, E, dv = topology(H, X, a)
    if isinstance(model, HyperGCN):
        model.structure = Laplacian(X.shape[0], to_edge_dict(H), X.detach().cpu().numpy(),
                                    a.mediators, a.projection)
    elif isinstance(model, HGNN):
        model.V, model.E, model.n_edges = V, E, H.shape[1]
        model.dv = torch.where(dv > 0, dv.clamp_min(1).rsqrt(), torch.zeros_like(dv))
    elif isinstance(model, EquivSetGNN):
        model.edge_index = torch.stack([V, E])
    else:
        model.V, model.E = V, E
    model._incidence = H
    return model


def forward_model(model, X):
    if isinstance(model, EquivSetGNN):
        return F.log_softmax(model(SimpleNamespace(x=X, edge_index=model.edge_index)), dim=1)
    return model(X)


def initialise(X, Y, G, args, X_injected=None, H_injected=None, unseen=None):
    """Construct one model; when an injected incidence is supplied it is authoritative."""
    if (X_injected is None) != (H_injected is None):
        raise ValueError("Provide both X_injected and H_injected")
    a = copy.copy(args)
    if H_injected is None:
        if unseen is not None:
            unseen = set(unseen)
            G = {k: set(v) - unseen for k, v in G.items()}
        H = model_incidence(incidence(G, X.shape[0]), a)
    else:
        if unseen is not None:
            raise ValueError("unseen cannot be combined with an injected incidence")
        X = X_injected.to(device=X.device, dtype=X.dtype) if isinstance(X_injected, torch.Tensor) else torch.as_tensor(X_injected, device=X.device, dtype=X.dtype)
        H = as_incidence(H_injected)
    HH, V, E, _ = topology(H, X, a)
    nfeat, nclass = X.shape[1], int(Y.max()) + 1
    if a.model_name == "UniGCNII":
        model = UniGCNII(a, nfeat, a.nhid, nclass, a.nlayer, a.nhead, V, E)
    elif a.model_name == "HyperGCN":
        a.fast, a.mediators = True, True
        a.projection = np.random.default_rng(a.seed).random(nfeat)
        model = HyperGCN(a, nfeat, a.nhid, nclass, a.nlayer,
                         X.shape[0], to_edge_dict(HH), X.detach().cpu().numpy())
    elif a.model_name == "HGNN":
        model = HGNN(nfeat, nclass, a)
    elif a.model_name == "EDGNN":
        a.input_dropout = a.input_drop
        model = EquivSetGNN(nfeat, nclass, a)
    else:
        model = UniGNN(a, nfeat, a.nhid, nclass, a.nlayer, a.nhead, V, E)
    model = model.to(X.device)
    if a.model_name == "UniGCNII":
        optim = torch.optim.Adam([dict(params=model.convs[1:-1].parameters(), weight_decay=0.01),
                                  dict(params=list(model.convs[0:1].parameters()) +
                                                   list(model.convs[-1:].parameters()), weight_decay=5e-4)], lr=a.lr)
    else:
        optim = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.wd)
    model._hypernear_args = a
    bind_structure(model, H, X)
    return model, optim, X, H


def compute_homophily(H, X, data=None, dataset=None, *unused):
    """Eq. (10) with the mean within each hyperedge, averaged over positive similarities."""
    H = as_incidence(H)
    X = X.detach().cpu().numpy() if isinstance(X, torch.Tensor) else np.asarray(X)
    if H.shape[0] != X.shape[0]:
        raise ValueError("Incidence/features mismatch")
    dv = np.asarray(H.sum(1)).ravel()
    sizes = np.asarray(H.sum(0)).ravel()
    de = np.divide(np.asarray(H.T @ dv).ravel(), sizes, out=np.zeros_like(sizes), where=sizes > 0)
    inv_e = np.divide(1., sizes * np.sqrt(de), out=np.zeros_like(sizes), where=de > 0)
    inv_v = np.divide(1., np.sqrt(dv), out=np.zeros_like(dv), where=dv > 0)
    dot, aggr_sq, original_sq = (np.zeros(X.shape[0], dtype=np.float64) for _ in range(3))
    for start in range(0, X.shape[1], 128):
        part = X[:, start:start+128]
        hv = (H @ ((H.T @ part) * inv_e[:, None])) * inv_v[:, None]
        dot += np.einsum("ij,ij->i", hv, part)
        aggr_sq += np.einsum("ij,ij->i", hv, hv)
        original_sq += np.einsum("ij,ij->i", part, part)
    norm = np.sqrt(aggr_sq * original_sq)
    sims = np.divide(dot, norm, out=np.zeros_like(dot), where=norm > 0)
    positive = sims[sims > 0]
    return float(positive.mean()) if positive.size else 0.0


class SplitHomophily:
    """compute_homophily(hstack([original, injected]), X) while injected hyperedges are split.

    A split keeps every membership, so only the members of the hyperedge that is split
    get a new value. Every node must be in at most one injected hyperedge.
    """
    def __init__(self, original, injected, X):
        self.X = X.detach().cpu().numpy().astype(np.float32)
        self.square = np.einsum("ij,ij->i", self.X, self.X, dtype=np.float64)
        original, injected = as_incidence(original), as_incidence(injected)
        if np.asarray(injected.sum(1)).max(initial=0) > 1:
            raise ValueError("A node is in more than one injected hyperedge")
        self.degree = np.asarray(original.sum(1)).ravel() + np.asarray(injected.sum(1)).ravel()
        self.base = np.asarray(original @ self._messages(original), dtype=np.float32)
        self.values = self._cosine(self.base + injected @ self._messages(injected), np.arange(len(self.X)))

    def _messages(self, edges):
        size = np.asarray(edges.sum(0)).ravel()
        total = np.asarray(edges.T @ self.degree).ravel()
        scale = np.divide(1., np.sqrt(size * total), out=np.zeros(len(size)), where=total > 0)
        return (edges.T @ self.X) * scale[:, None].astype(np.float32)

    def _cosine(self, aggregated, nodes):
        dot = np.einsum("ij,ij->i", aggregated, self.X[nodes], dtype=np.float64)
        norm = np.sqrt(np.einsum("ij,ij->i", aggregated, aggregated, dtype=np.float64) * self.square[nodes])
        return np.divide(dot, norm, out=np.zeros(len(nodes)), where=norm > 0)

    def split(self, edges, columns):
        """Per-node values after the hyperedges in columns of edges have changed."""
        part = sp.csc_matrix(edges)[:, columns].tocsr()
        nodes = np.flatnonzero(part.getnnz(axis=1))
        values = self.values.copy()
        values[nodes] = self._cosine(self.base[nodes] + part[nodes] @ self._messages(part), nodes)
        return values

    @staticmethod
    def mean(values):
        positive = values[values > 0]
        return float(positive.mean()) if positive.size else 0.0


def homophily_loss(before, after, tolerance=0.1):
    if tolerance <= 0:
        raise ValueError("tau must be positive")
    return (after - before) ** 2 / tolerance
