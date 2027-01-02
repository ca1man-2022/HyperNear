"""HyperNear node injection and structural updates on sparse incidence matrices.

The modified incidence follows Eq. (4) of the paper, H' = [[H, I_e], [I_v, H_new]]:
  I_v   injected nodes joining the selected original hyperedges (Algorithm 1, line 8);
  I_e   original nodes of the selected hyperedges joining the injected hyperedge
        (Sec. 4.1 "all injected nodes are connected to nodes in the selected
        hyperedge"; Fig. 2);
  H_new injected nodes joining the injected hyperedge.
H itself and the original features are never changed (Definition 2.1).
"""
import numpy as np
import scipy.sparse as sp
import torch


class HypergraphAttack:
    def __init__(self, adj_matrix, features, device=None, seed=4202):
        self.adj_matrix = sp.csr_matrix(adj_matrix, dtype=np.float32)
        self.features = torch.as_tensor(features, dtype=torch.float32)
        self.device = self.features.device if device is None else torch.device(device)
        self.features = self.features.to(self.device)
        self.rng = np.random.default_rng(seed)
        self.info = {}

    def inject_nodes(self, k=10, injection_ratio=0.05, nodes_per_hyperedge=1,
                     perturbation_std=0.5, budget=None, connect_original=True):
        """Build the initial injected hypergraph (Sec. 4.1; Algorithm 1, lines 3-16).

        k: requested number of hyperedges, selected uniformly at random.
        nodes_per_hyperedge: m in Algorithm 1. Each injected node joins one selected
            hyperedge, so at most floor(q / m) hyperedges are used;
            nodes left over are spread over the selected hyperedges.
        budget: optional bound B on the number of added incidences. An injection
            that would exceed it is reverted (lines 11-15). None means no extra bound.
        connect_original: False drops I_e, i.e. the injected hyperedge holds injected
            nodes only.
        """
        if not 0 <= injection_ratio <= 1 or perturbation_std < 0 or nodes_per_hyperedge < 1 or k < 0:
            raise ValueError("Invalid injection parameters")
        n, m = self.adj_matrix.shape
        q = int(n * injection_ratio)
        candidates = np.flatnonzero(self.adj_matrix.getnnz(axis=0))
        effective = min(k, len(candidates), max(1, q // nodes_per_hyperedge)) if q else 0
        if q and effective == 0:
            raise ValueError("Nonzero injection requires at least one selected hyperedge")
        if budget is not None and q > budget:
            raise ValueError(f"The injected hyperedge alone needs {q} incidences, exceeds budget {budget}")
        if q == 0:
            self.original_edges = self.adj_matrix.copy()
            self.injected_edges = sp.csr_matrix((n, 0), dtype=np.float32)
            self.info = dict(injected_nodes=0, selected_hyperedges=0, reverted_hyperedges=0,
                             added_iv=0, added_ie=0, added_new=0)
            return self.features.clone(), self.original_edges.copy(), 0, []
        source = self.rng.choice(n, size=q, replace=False)
        noise = self.rng.normal(0, perturbation_std, size=(q, self.features.shape[1])).astype(np.float32)
        base = self.features[torch.as_tensor(source, device=self.device)]
        x = torch.cat([self.features, base + torch.as_tensor(noise, device=self.device)], dim=0)
        selected = self.rng.choice(candidates, size=effective, replace=False)
        assigned = np.resize(selected, q)
        members = self.adj_matrix.tocsc()
        used, attached, rows = q, np.zeros(n, dtype=bool), np.zeros(q, dtype=bool)
        kept = 0
        for edge in selected:
            joining = assigned == edge
            originals = members.indices[members.indptr[edge]:members.indptr[edge+1]] if connect_original else []
            fresh = [v for v in originals if not attached[v]]
            cost = int(joining.sum()) + len(fresh)
            if budget is not None and used + cost > budget:
                continue
            used, kept = used + cost, kept + 1
            rows |= joining
            attached[fresh] = True
        rows = np.flatnonzero(rows)
        original = sp.vstack([self.adj_matrix, sp.csr_matrix(
            (np.ones(len(rows), dtype=np.float32), (rows, assigned[rows])), shape=(q, m))], format="csr")
        inside = np.concatenate([np.flatnonzero(attached), n + np.arange(q)])
        injected = sp.csr_matrix((np.ones(len(inside), dtype=np.float32), (inside, np.zeros(len(inside), dtype=int))),
                                 shape=(n+q, 1))
        self.original_edges, self.injected_edges = original, injected
        self.info = dict(injected_nodes=q, selected_hyperedges=kept, reverted_hyperedges=effective-kept,
                         added_iv=len(rows), added_ie=int(attached.sum()), added_new=q)
        return x, sp.hstack([original, injected], format="csr"), kept, list(range(n, n+q))

    def random_split_hyperedge(self, edges):
        """Randomly split one injected hyperedge in two (Algorithm 1, line 18).

        Each part keeps at least one injected node (Fig. 2): an attacker who only
        controls injected nodes cannot create a hyperedge without one. Memberships,
        and hence the number of added incidences, are preserved. The parts are the
        columns self.split_columns of the result.
        """
        n = self.adj_matrix.shape[0]
        csc = sp.csc_matrix(edges)
        csc.sort_indices()
        cols = np.repeat(np.arange(csc.shape[1]), np.diff(csc.indptr))
        injected = np.bincount(cols[csc.indices >= n], minlength=csc.shape[1])
        eligible = np.flatnonzero(injected >= 2)
        if eligible.size == 0:
            return None
        idx = int(self.rng.choice(eligible))
        nodes = csc.indices[csc.indptr[idx]:csc.indptr[idx+1]]
        new, old = nodes[nodes >= n].copy(), nodes[nodes < n].copy()
        self.rng.shuffle(new)
        moved = new[int(self.rng.integers(1, len(new))):]
        if len(old):
            self.rng.shuffle(old)
            moved = np.concatenate([moved, old[int(self.rng.integers(0, len(old) + 1)):]])
        cols[(cols == idx) & np.isin(csc.indices, moved)] = csc.shape[1]
        self.split_columns = [idx, csc.shape[1]]
        return sp.csr_matrix((csc.data, (csc.indices, cols)), shape=(csc.shape[0], csc.shape[1] + 1))
