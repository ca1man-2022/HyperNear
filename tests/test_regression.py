import tempfile
import unittest
from pathlib import Path
import pickle
from unittest.mock import patch
import numpy as np
import scipy.sparse as sp
import torch
import config
from data import data
from NIA import HypergraphAttack
from main import run_experiment, seed_all
from prepare import (incidence, initialise, bind_structure, forward_model, self_loops,
                     compute_homophily, model_incidence)
from model.ops import scatter, softmax


def args(model="UniGCN", extra=()):
    a = config.parse(["--model-name", model, "--epochs", "2", "--n-runs", "1",
                      "--nhid", "4", "--nhead", "2", "--split-steps", "3",
                      "--ir", "0.25", "--dropout", "0", "--input-drop", "0", *extra])
    a.device = "cpu"
    return a


class Regression(unittest.TestCase):
    def setUp(self):
        seed_all(4202)
        self.x = torch.rand(20, 4)
        self.y = torch.arange(20) % 2
        self.g = {i: [i, (i+1) % 20, (i+3) % 20] for i in range(20)}
        self.h = incidence(self.g, 20)
        self.tr = torch.arange(0, 10)
        self.te = torch.arange(10, 20)

    def test_incidence_authoritative(self):
        raw = HypergraphAttack(self.h, self.x).inject_nodes(2, .25)
        x, h, _, _ = raw
        for name in ("UniGCN", "UniSAGE", "UniGIN", "UniGAT", "UniGCNII",
                     "HyperGCN", "HGNN", "EDGNN"):
            with self.subTest(model=name):
                m, opt, nx, nh = initialise(self.x, self.y, self.g, args(name, ["--add-self-loop"]), x, h)
                self.assertEqual((nh != h).nnz, 0)
                self.assertEqual((m._incidence != h).nnz, 0)
                self.assertEqual(forward_model(m, nx).shape, (25, 2))
                loss = torch.nn.functional.nll_loss(forward_model(m, nx)[self.tr], self.y[self.tr])
                opt.zero_grad()
                loss.backward()
                opt.step()
                self.assertTrue(torch.isfinite(loss))
                before = {k: v.detach().clone() for k, v in m.state_dict().items()}
                bind_structure(m, h, x)
                self.assertTrue(all(torch.equal(v, m.state_dict()[k]) for k, v in before.items()))
                bind_structure(m, self.h, self.x)
                self.assertEqual(forward_model(m, self.x).shape, (20, 2))
                self.assertTrue(all(torch.equal(v, m.state_dict()[k]) for k, v in before.items()))

    def test_rebind_changes_output_not_weights(self):
        m, _, _, _ = initialise(self.x, self.y, self.g, args())
        m.eval()
        before = forward_model(m, self.x).detach()
        state = {k: v.clone() for k, v in m.state_dict().items()}
        h = self.h.tolil()
        h[0, 1] = 1
        bind_structure(m, h, self.x)
        after = forward_model(m, self.x).detach()
        self.assertFalse(torch.allclose(before, after))
        self.assertTrue(all(torch.equal(v, m.state_dict()[k]) for k, v in state.items()))
        bind_structure(m, self.h, self.x)
        torch.testing.assert_close(before, forward_model(m, self.x).detach())

    def test_injection_and_split_invariants(self):
        attack = HypergraphAttack(self.h, self.x, seed=5)
        x, h, k, ids = attack.inject_nodes(5, .25, budget=10)
        x2, h2, k2, ids2 = HypergraphAttack(self.h, self.x, seed=5).inject_nodes(5,.25, budget=10)
        torch.testing.assert_close(x, x2)
        self.assertEqual((h != h2).nnz, 0)
        self.assertEqual((k, ids), (k2, ids2))
        self.assertEqual(len(ids), 5)
        torch.testing.assert_close(x[:20], self.x)
        self.assertEqual((h[:20,:20] != self.h).nnz, 0)
        self.assertEqual(h[:20,20:].nnz, 0)
        self.assertEqual(h.nnz-self.h.nnz, 10)
        e = attack.injected_edges
        while True:
            split = attack.random_split_hyperedge(e)
            if split is None:
                break
            np.testing.assert_array_equal(split.getnnz(1), e.getnnz(1))
            self.assertEqual(split.shape[1], e.shape[1]+1)
            e = split
        self.assertEqual(e.shape[1], 5)
        with self.assertRaises(ValueError):
            attack.inject_nodes(5,.25,budget=9)

    def test_no_injection(self):
        x,h,k,ids = HypergraphAttack(self.h,self.x).inject_nodes(0, 0)
        self.assertEqual((h != self.h).nnz, 0)
        torch.testing.assert_close(x,self.x)
        self.assertEqual((k,ids), (0,[]))

    def test_singleton_no_duplicate(self):
        h = incidence({"a":[0], "b":[0], "c":[1,2]}, 4)
        updated = self_loops(h)
        self.assertEqual(updated.shape, (4,6))
        self.assertEqual((updated[:,:3] != h).nnz, 0)
        self.assertEqual(updated[0,3:].nnz, 0)

    def test_candidate_search_uses_one_pretrained_instance(self):
        import main
        with patch.object(main, "initialise", wraps=main.initialise) as init:
            result,h,x,model = run_experiment(args(), self.x, self.y, self.g, self.tr, self.te)
            self.assertEqual(init.call_count,1)
        self.assertGreaterEqual(result["final_objective"], result["initial_objective"])
        self.assertTrue(all(not p.requires_grad for p in model.parameters()))
        self.assertEqual((model._incidence != model_incidence(h,args())).nnz,0)
        self.assertEqual((h[:20,:20] != self.h).nnz,0)
        self.assertEqual(result["added_incidences"],10)

    def test_test_labels_do_not_affect_candidates(self):
        seed_all(9)
        a = args()
        r,h,x,_ = run_experiment(a,self.x,self.y,self.g,self.tr,self.te)
        altered = self.y.clone()
        altered[self.te] = 1-altered[self.te]
        seed_all(9)
        r2,h2,x2,_ = run_experiment(a,self.x,altered,self.g,self.tr,self.te)
        self.assertAlmostEqual(r["final_objective"],r2["final_objective"])
        self.assertEqual((h != h2).nnz,0)
        torch.testing.assert_close(x,x2)

    def test_homophily_dense_reference(self):
        h = self.h.toarray()
        v = h.sum(1)
        e = (h.T @ v) / h.sum(0)
        a = (h / np.sqrt(e)[None,:]) @ (h.T / h.sum(0)[:,None]) / np.sqrt(v)[:,None]
        hv = torch.from_numpy(a) @ self.x
        expected = torch.nn.functional.cosine_similarity(hv,self.x).numpy()
        self.assertAlmostEqual(compute_homophily(self.h,self.x), float(expected[expected>0].mean()), places=6)

    def test_native_scatter(self):
        x=torch.tensor([[1.,2.],[3.,4.],[6.,7.]])
        ids=torch.tensor([0,0,2])
        torch.testing.assert_close(scatter(x,ids,dim_size=4,reduce="mean"),torch.tensor([[2.,3.],[0.,0.],[6.,7.],[0.,0.]]))
        z=softmax(x,ids,4)
        torch.testing.assert_close(scatter(z,ids,dim_size=4)[[0,2]],torch.ones(2,2))

    def test_data_loader_fixed_split(self):
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/"cocitation"/"cora"
            (path/"splits").mkdir(parents=True)
            for name,value in {"features.pickle":sp.csr_matrix(self.x.numpy()),
                   "hypergraph.pickle":self.g, "labels.pickle":self.y.numpy(),
                   "splits/1.pickle":{"train":self.tr.numpy(),"test":self.te.numpy()}}.items():
                with (path/name).open("wb") as f:
                    pickle.dump(value,f)
            a=args(extra=["--data","cocitation","--dataset","cora","--data-root",root])
            dataset,tr,te=data.load(a)
            np.testing.assert_array_equal(dataset["labels"].argmax(1),self.y.numpy())
            np.testing.assert_array_equal(tr,self.tr.numpy())
            np.testing.assert_array_equal(te,self.te.numpy())


if __name__ == "__main__":
    unittest.main()
