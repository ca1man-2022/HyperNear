import json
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
import main as main_module
from baselines import fast_gradient_attack, node_degree_attack, random_injection
from main import run_experiment, seed_all, train_clean
from prepare import (incidence, initialise, bind_structure, forward_model, self_loops,
                     compute_homophily, model_incidence, SplitHomophily)
from model.ops import scatter, softmax


def args(model="UniGCN", extra=()):
    a = config.parse(["--model-name", model, "--epochs", "2", "--n-runs", "1",
                      "--nhid", "4", "--nhead", "2", "--split-steps", "3",
                      "--ir", "0.25", "--dropout", "0", "--input-drop", "0", *extra])
    a.device = "cpu"
    return a


def options(**values):
    a = args()
    for name, value in values.items():
        setattr(a, name, value)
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

    def inject(self, connect, seed=5, **kw):
        attack = HypergraphAttack(self.h, self.x, seed=seed)
        kw = {"nodes_per_hyperedge": 2, **kw}
        return attack, attack.inject_nodes(5, .25, connect_original=connect, **kw)

    def test_injection_blocks_follow_eq4(self):
        for connect in (True, False):
            with self.subTest(connect_original=connect):
                attack, (x, h, k, ids) = self.inject(connect)
                _, (x2, h2, _, _) = self.inject(connect)
                torch.testing.assert_close(x, x2)
                self.assertEqual((h != h2).nnz, 0)
                self.assertEqual((k, len(ids)), (2, 5))  # q=5 injected nodes, m=2 -> floor(5/2) hyperedges
                # H and the original features are unchanged
                torch.testing.assert_close(x[:20], self.x)
                self.assertEqual((h[:20, :20] != self.h).nnz, 0)
                # I_v: every injected node joins exactly one selected hyperedge
                iv = h[20:, :20]
                np.testing.assert_array_equal(iv.getnnz(1), np.ones(5))
                selected = np.flatnonzero(iv.getnnz(0))
                self.assertEqual(len(selected), 2)
                # H_new: all injected nodes share the injected hyperedge
                self.assertEqual(h[20:, 20:].nnz, 5)
                # I_e: exactly the original nodes of the selected hyperedges, or nothing
                expected = np.unique(self.h.tocsc()[:, selected].indices) if connect else []
                np.testing.assert_array_equal(np.flatnonzero(h[:20, 20:].getnnz(1)), expected)
                self.assertEqual(h.nnz - self.h.nnz, 10 + len(expected))
                self.assertEqual(attack.info["added_iv"] + attack.info["added_ie"] + attack.info["added_new"], h.nnz - self.h.nnz)

    def test_split_invariants(self):
        for connect in (True, False):
            with self.subTest(connect_original=connect):
                attack, _ = self.inject(connect)
                e = attack.injected_edges
                while True:
                    split = attack.random_split_hyperedge(e)
                    if split is None:
                        break
                    np.testing.assert_array_equal(split.getnnz(1), e.getnnz(1))  # memberships preserved
                    self.assertEqual(split.shape[1], e.shape[1] + 1)
                    self.assertTrue((split[20:].getnnz(0) >= 1).all())  # no hyperedge without an injected node
                    self.assertTrue(np.all(split.data == 1))
                    e = split
                self.assertEqual(e.shape[1], 5)

    def test_budget_reverts_injection(self):
        attack, (_, h, k, _) = self.inject(True, budget=12)
        self.assertLessEqual(h.nnz - self.h.nnz, 12)
        self.assertEqual(k + attack.info["reverted_hyperedges"], 2)
        self.assertGreater(attack.info["reverted_hyperedges"], 0)
        with self.assertRaises(ValueError):
            self.inject(True, budget=4)

    def test_perturbation_scale(self):
        quiet = self.inject(True, perturbation_std=0.)[1][0][20:]
        self.assertTrue(all(any(torch.equal(row, o) for o in self.x) for row in quiet))
        loud = self.inject(True, perturbation_std=.5)[1][0][20:]
        self.assertAlmostEqual(float((loud - quiet).std()), .5, delta=.2)

    def test_attack_changes_original_nodes(self):
        """The structural update must reach original nodes."""
        m, _, _, _ = initialise(self.x, self.y, self.g, args())
        m.eval()
        attack, (x, h, _, _) = self.inject(True)
        bind_structure(m, h, x)
        before = forward_model(m, x)[:20].detach()
        split = attack.random_split_hyperedge(attack.injected_edges)
        bind_structure(m, sp.hstack([attack.original_edges, split], format="csr"), x)
        self.assertFalse(torch.allclose(before, forward_model(m, x)[:20].detach()))

    def test_development_folds_never_touch_test(self):
        labels = np.arange(100) % 5
        train, test = np.arange(0, 40), np.arange(40, 100)
        seen = []
        for fold in range(1, 6):
            fit, val = data.development_fold(train, labels, fold, split=3)
            self.assertFalse(set(fit) & set(val) or set(fit) & set(test) or set(val) & set(test))
            self.assertEqual(set(fit) | set(val), set(train))
            self.assertEqual(set(labels[fit]), set(range(5)))
            seen += val.tolist()
        self.assertEqual(sorted(seen), train.tolist())

    def test_random_split(self):
        train, valid, test = data.random_split(41, .5, .25, seed=3)
        self.assertEqual((len(train), len(valid), len(test)), (20, 10, 11))
        self.assertEqual(sorted(np.concatenate([train, valid, test])), list(range(41)))
        np.testing.assert_array_equal(train, data.random_split(41, .5, .25, seed=3)[0])
        self.assertFalse(np.array_equal(train, data.random_split(41, .5, .25, seed=4)[0]))

    def test_transfer_settings(self):
        a = config.parse(["--method", "EDGNN", "--dname", "coauthor_dblp"], transfer=True)
        self.assertEqual((a.split_scheme, a.epochs, a.MLP_hidden, a.Classifier_hidden, a.restart_alpha), ("random", 500, 128, 96, 0.))
        self.assertTrue(a.add_self_loop and not a.raw_features)
        self.assertEqual(config.parse(["--method", "EDGNN", "--dname", "pubmed"], transfer=True).All_num_layers, 8)
        a = config.parse(["--method", "HyperGCN"], transfer=True)
        self.assertEqual((a.add_self_loop, a.lr, a.wd), (False, 0.01, 5e-4))
        a = config.parse(["--method", "HGNN", "--epochs", "7", "--MLP_hidden", "32", "--no-add-self-loop"], transfer=True)
        self.assertEqual((a.epochs, a.MLP_hidden, a.add_self_loop), (7, 32, False))  # the command line wins
        a = config.parse(["--model-name", "UniGCN"])
        self.assertEqual((a.split_scheme, a.epochs, a.raw_features, a.add_self_loop, a.attack), ("fixed", 200, False, False, "hypernear"))

    def test_hypergcn_trains_every_class(self):
        m, _, _, _ = initialise(self.x, self.y, self.g, args("HyperGCN"))
        with torch.no_grad():
            m.layers[-1].bias[1] = -5.  # the score of class 1 is negative for all nodes
        torch.nn.functional.nll_loss(forward_model(m, self.x), self.y).backward()
        self.assertGreater(float(m.layers[-1].bias.grad[1].abs()), 0.)

    def test_validation_keeps_the_best_epoch(self):
        seed_all(0)
        m, o, _, _ = initialise(self.x, self.y, self.g, args())
        valid, seen = torch.arange(10, 15), []
        original = main_module.evaluate
        with patch.object(main_module, "evaluate", side_effect=lambda *v: seen.append(original(*v)) or seen[-1]):
            train_clean(m, o, self.x, self.y, torch.arange(10), 12, valid)
        self.assertEqual(len(seen), 12)
        self.assertEqual(original(m, self.x, self.y, valid), max(seen))

    def test_baseline_budgets(self):
        a = options(attack="random", ir=.25, perturbation_std=.5)
        for kind in ("normalized", "noise"):
            a.random_features = kind
            x, h, report = random_injection(self.h, self.x, a, np.random.default_rng(1))
            self.assertEqual((x.shape[0], h.shape, report["injected_nodes"]), (25, (25, self.h.shape[1] + 5), 5))
            torch.testing.assert_close(x[:20], self.x)
            self.assertEqual((h[:20, :self.h.shape[1]] != self.h).nnz, 0)
            self.assertEqual(h[20:, :self.h.shape[1]].nnz, 0)
            pairs = h[:, self.h.shape[1]:]
            np.testing.assert_array_equal(pairs[:20].getnnz(0), np.ones(5))  # one original node per injected node
            np.testing.assert_array_equal(pairs[20:].toarray(), np.eye(5))
            self.assertEqual(int((pairs[:20].getnnz(1) > 0).sum()), 5)
            if kind == "normalized":
                torch.testing.assert_close(x[20:].sum(1), self.x.sum(1).mean().expand(5))
        x, h, _ = node_degree_attack(self.h, self.x, a, np.random.default_rng(1))
        changed = np.flatnonzero((x != self.x).any(1).numpy())
        degree = np.asarray(self.h.sum(1)).ravel()
        self.assertEqual(len(changed), 5)
        self.assertLessEqual(degree[changed].max(), np.delete(degree, changed).min())
        self.assertEqual((h != self.h).nnz, 0)

    def test_fga_follows_the_training_gradient(self):
        a = options(attack="fga", ir=.25, perturbation_std=.5, fga_level="node", fga_steps=1)
        m, _, _, _ = initialise(self.x, self.y, self.g, a)
        m.eval()
        ids = torch.arange(8)
        x = self.x.clone().requires_grad_(True)
        gradient, = torch.autograd.grad(torch.nn.functional.nll_loss(forward_model(m, x)[ids], self.y[ids]), x)
        for steps in (1, 3):
            a.fga_steps = steps
            new, h, _ = fast_gradient_attack(m, self.h, self.x, self.y, ids, a)
            hidden = self.y.clone()
            hidden[8:] = (hidden[8:] + 1) % (int(self.y.max()) + 1)
            torch.testing.assert_close(new, fast_gradient_attack(m, self.h, self.x, hidden, ids, a)[0])  # other labels unused
            self.assertEqual(int((new != self.x).any(1).sum()), 5)
            self.assertEqual((h != self.h).nnz, 0)
            if steps == 1:
                top = gradient.abs().sum(1).topk(5).indices
                torch.testing.assert_close((new - self.x)[top], .5 * gradient[top].sign())

    def test_fga_entry_level(self):
        a = options(attack="fga", ir=.25, perturbation_std=.5)
        self.assertEqual(a.fga_level, "entry")  # the default
        m, _, _, _ = initialise(self.x, self.y, self.g, a)
        m.eval()
        ids = torch.arange(8)
        x = self.x.clone().requires_grad_(True)
        gradient, = torch.autograd.grad(torch.nn.functional.nll_loss(forward_model(m, x)[ids], self.y[ids]), x)
        new, h, report = fast_gradient_attack(m, self.h, self.x, self.y, ids, a)
        changed = new != self.x
        self.assertEqual((int(changed.sum()), report["modified_entries"]), (5, 5))
        self.assertTrue(changed.flatten()[gradient.abs().argmax()])  # the first iteration
        torch.testing.assert_close((new - self.x)[changed].abs(), torch.full((5,), .5))
        self.assertEqual((h != self.h).nnz, 0)

    def test_command_line_run(self):
        with tempfile.TemporaryDirectory() as root:
            base = Path(root) / "data" / "cocitation" / "cora"
            (base / "splits").mkdir(parents=True)
            content = {"features": sp.csr_matrix(self.x.numpy()), "labels": self.y.tolist(), "hypergraph": self.g}
            content.update({f"splits/{i}": {"train": list(range(i, 10)), "test": list(range(10, 20))} for i in (1, 2, 3)})
            for name, value in content.items():
                with (base / f"{name}.pickle").open("wb") as f:
                    pickle.dump(value, f)
            common = ["--data-root", str(Path(root) / "data"), "--out-dir", str(Path(root) / "runs"), "--device", "cpu", "--nostdout",
                      "--epochs", "2", "--ir", "0.25", "--split", "2", "--n-runs", "2"]
            main_module.main(["--data", "cocitation", "--dataset", "cora", "--model-name", "UniGCN", *common])
            main_module.main(["--dname", "cora", "--method", "HGNN", *common], transfer=True)
            files = sorted(f for f in (Path(root) / "runs").glob("*/*/*") if f.is_file())
            self.assertEqual([f.name for f in files], ["result.log"] * 2)
            for file in files:
                lines = file.read_text().splitlines()
                self.assertIn("split=2", lines[0])
                self.assertIn("seed=4202", lines[0])
                self.assertEqual([line.split(", accuracy")[0] for line in lines if line.startswith("Split ")],
                                 ["Split 2, seed 4202", "Split 3, seed 4203"])
                runs = [json.loads(line) for line in lines if line.startswith('{"attack"')]
                mean = json.loads(lines[-1])["fixed_accuracy"]["mean"]
                self.assertAlmostEqual(mean, np.mean([r["fixed_accuracy"] for r in runs]))

    def test_every_attack_runs_under_both_protocols(self):
        for attack in ("hypernear", "random", "nda", "fga"):
            with self.subTest(attack=attack):
                a = options(attack=attack, ir=.25, protocol="poisoning", epochs=2, split_steps=2)
                result, h, x, _ = run_experiment(a, self.x, self.y, self.g, torch.arange(10), torch.arange(15, 20), valid_idx=torch.arange(10, 15))
                self.assertEqual(h.shape[0], x.shape[0])
                self.assertEqual(result.get("modified_entries") or max(result["injected_nodes"], result.get("modified_nodes", 0)), 5)
                self.assertTrue(all(np.isfinite(result[k]) for k in ("clean_accuracy", "fixed_accuracy", "poisoning_accuracy")))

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
        self.assertEqual(result["added_incidences"], result["added_iv"]+result["added_ie"]+result["added_new"])
        self.assertEqual(result["injected_nodes"], 5)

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

    def test_split_homophily_matches_the_full_computation(self):
        for connect in (True, False):
            attack, (x, _, _, _) = self.inject(connect, seed=3)
            edges = attack.injected_edges
            tracker = SplitHomophily(attack.original_edges, edges, x)
            for _ in range(4):
                edges = attack.random_split_hyperedge(edges)
                tracker.values = tracker.split(edges, attack.split_columns)
                full = compute_homophily(sp.hstack([attack.original_edges, edges]), x)
                self.assertAlmostEqual(tracker.mean(tracker.values), full, places=6)

    def test_attack_labels(self):
        m, _, _, _ = initialise(self.x, self.y, self.g, args())
        ids, labels = main_module.attack_labels(m, self.h, self.x, self.y, self.tr, options(attack_labels="train"))
        self.assertTrue(torch.equal(ids, self.tr) and torch.equal(labels, self.y[self.tr]))
        ids, labels = main_module.attack_labels(m, self.h, self.x, self.y, self.tr, args())
        self.assertEqual(len(ids), 20)
        self.assertTrue(torch.equal(labels[self.tr], self.y[self.tr]))
        self.assertTrue(torch.equal(labels[self.te], forward_model(m, self.x).argmax(1)[self.te]))

    def test_split_proposals(self):
        def proposals(steps):
            with patch.object(HypergraphAttack, "random_split_hyperedge", autospec=True) as split:
                split.side_effect = lambda attack, edges: (setattr(attack, "split_columns", [0]), edges)[1]
                return run_experiment(options(split_steps=steps, epochs=1), self.x, self.y, self.g, self.tr, self.te)[0]["split_proposals"]
        self.assertEqual(proposals(3), 3)
        self.assertEqual(proposals(None), 400)
        self.assertEqual(config.parse([]).split_steps, None)

    def test_hyperparameter_grid_of_the_paper(self):
        for weight in (-.1, .1, .6):
            for ratio in (.01, .25):
                a = config.parse(["--lambda_h", str(weight), "--ir", str(ratio)])
                self.assertEqual((a.lambda_h, a.ir), (weight, ratio))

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
