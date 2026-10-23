"""Tests for the graph transformer, on synthetic patients (no real graph needed).
Run from the main folder: python -m unittest tests.test_gps"""
import inspect
import os
import sys
import unittest

import networkx as nx
import numpy as np
import torch
from torch_geometric.data import Batch, Data

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from gps import MODEL_INPUTS, GPSModel, model_inputs, predict, predict_cue, train_gps

NODE_DIM, EDGE_DIM, PE_DIM = 43, 8, 16


def rwse(g, steps=PE_DIM):
    """Random-walk return probabilities for 1..steps steps (isolated memories get zeros)."""
    a = nx.to_numpy_array(g, nodelist=sorted(g))
    deg = a.sum(1, keepdims=True)
    p = np.divide(a, deg, out=np.zeros_like(a), where=deg > 0)
    out, pk = [], np.eye(len(a))
    for _ in range(steps):
        pk = pk @ p
        out.append(np.diag(pk))
    return torch.tensor(np.stack(out, 1), dtype=torch.float)


def synthetic_patient(seed, n=136, m=540, graph_seed=0):
    """One fake patient with the contract's fields. The label depends on the memory's own x[:, 0] and its
    neighbours' mean, so it can be learned; obs shows the answer counts of a random 20%."""
    g = nx.gnm_random_graph(n, m, seed=graph_seed)
    rng = np.random.default_rng(seed)
    und = sorted(tuple(sorted(e)) for e in g.edges())
    und_index = torch.tensor(und, dtype=torch.long).t()
    und_attr = torch.tensor(np.random.default_rng(graph_seed).random((len(und), EDGE_DIM)), dtype=torch.float)

    x = rng.normal(size=(n, NODE_DIM))
    nbr = np.array([np.mean([x[j, 0] for j in g[i]]) if g.degree(i) else 0.0 for i in range(n)])
    s = x[:, 0] + nbr
    y = np.where(s < -0.5, 0, np.where(s < 0.5, 1, 2))
    revealed = np.zeros(n, dtype=bool)
    revealed[rng.choice(n, size=round(0.2 * n), replace=False)] = True
    answers = rng.binomial(5, np.array([0.9, 0.4, 0.05])[y])
    obs = np.stack([revealed, revealed * answers / 5], 1)
    edge_y = [0 if 2 in (y[a], y[b]) else 0 if 1 in (y[a], y[b]) and rng.random() < 0.7 else 1 for a, b in und]

    return Data(x=torch.tensor(x, dtype=torch.float), obs=torch.tensor(obs, dtype=torch.float), pe=rwse(g),
                edge_index=torch.cat([und_index, und_index.flip(0)], 1), edge_attr=torch.cat([und_attr, und_attr]),
                und_edge_index=und_index, und_edge_attr=und_attr, num_nodes=n,
                y=torch.tensor(y, dtype=torch.long), edge_y=torch.tensor(edge_y, dtype=torch.float),
                revealed=torch.tensor(revealed), hops=torch.full((n,), -1, dtype=torch.long),
                cut_off=torch.zeros(n, dtype=torch.bool), cue_first=torch.full((n,), -1, dtype=torch.long),
                sim_seed=seed)


class Shapes(unittest.TestCase):
    def test_forward_on_a_batch(self):
        patients = [synthetic_patient(s) for s in range(3)]
        b = Batch.from_data_list(patients)
        model = GPSModel(NODE_DIM)
        node_logits, edge_logits = model(**model_inputs(b))
        self.assertEqual(node_logits.shape, (3 * 136, 3))
        self.assertEqual(edge_logits.shape, (3 * 540,))
        out = predict(model, patients)
        self.assertEqual(len(out), 3)
        for node_probs, edge_probs in out:
            self.assertEqual(node_probs.shape, (136, 3))
            self.assertEqual(edge_probs.shape, (540,))
            self.assertTrue(torch.allclose(node_probs.sum(-1), torch.ones(136)))
            self.assertTrue(((edge_probs >= 0) & (edge_probs <= 1)).all())

    def test_single_graph_gets_zero_batch(self):
        d = synthetic_patient(0)
        inputs = model_inputs(d)
        self.assertTrue((inputs["batch"] == 0).all())
        self.assertEqual(inputs["batch"].shape, (136,))

    def test_batched_prediction_equals_one_by_one(self):
        """Attention stays inside each patient: predicting together or alone gives the same numbers."""
        patients = [synthetic_patient(s) for s in range(3)]
        model = GPSModel(NODE_DIM).eval()
        together = predict(model, patients)
        for d, (node_probs, edge_probs) in zip(patients, together):
            alone_nodes, alone_edges = predict(model, [d])[0]
            self.assertTrue(torch.allclose(node_probs, alone_nodes, atol=1e-5))
            self.assertTrue(torch.allclose(edge_probs, alone_edges, atol=1e-5))


class EdgeHead(unittest.TestCase):
    def test_symmetric(self):
        torch.manual_seed(0)
        d = synthetic_patient(1)
        model = GPSModel(NODE_DIM).eval()
        inputs = model_inputs(d)
        with torch.no_grad():
            _, logits = model(**inputs)
            swapped = dict(inputs, und_edge_index=inputs["und_edge_index"].flip(0))
            _, logits_swapped = model(**swapped)
        self.assertTrue(torch.allclose(logits, logits_swapped, atol=1e-6))


class NoLeakage(unittest.TestCase):
    def test_forward_takes_exactly_model_inputs(self):
        params = list(inspect.signature(GPSModel.forward).parameters)[1:]  # without self
        self.assertEqual(tuple(params), MODEL_INPUTS)

    def test_model_inputs_drop_labels_and_eval_fields(self):
        for data in (synthetic_patient(0), Batch.from_data_list([synthetic_patient(0), synthetic_patient(1)])):
            inputs = model_inputs(data)
            self.assertEqual(set(inputs), set(MODEL_INPUTS))
            for key in ("y", "edge_y", "revealed", "hops", "cut_off", "cue_first", "sim_seed"):
                self.assertNotIn(key, inputs)


class Training(unittest.TestCase):
    def test_overfits_one_patient(self):
        d = synthetic_patient(5)
        model, history = train_gps([d], [d], seed=0, epochs=150, warmup=5, patience=150, lr=3e-3,
                                   dropout=0.0, attn_dropout=0.0)
        node_probs, edge_probs = predict(model, [d])[0]
        acc = (node_probs.argmax(-1) == d.y).float().mean().item()
        self.assertGreaterEqual(acc, 0.95, f"node accuracy {acc:.3f}")
        self.assertEqual(max(h["val_f1"] for h in history), max(history, key=lambda h: h["val_f1"])["val_f1"])

    def test_same_seed_same_history(self):
        train, val = [synthetic_patient(s) for s in range(6)], [synthetic_patient(s) for s in (10, 11)]
        kwargs = dict(seed=3, epochs=3, warmup=1, batch=4, hidden=32, layers=2)
        _, h1 = train_gps(train, val, **kwargs)
        _, h2 = train_gps(train, val, **kwargs)
        self.assertEqual(h1, h2)
        self.assertFalse(torch.are_deterministic_algorithms_enabled())  # the caller's setting is restored
        self.assertEqual(len(h1), 3)
        self.assertEqual(set(h1[0]), {"epoch", "loss", "val_f1", "val_edge_auroc", "lr"})

    def test_unknown_setting(self):
        d = synthetic_patient(0)
        with self.assertRaises(ValueError):
            train_gps([d], [d], learning_rate=1e-3)


class Cue(unittest.TestCase):
    """Hand-made patient: 10 memories, 2 and 6 are tellings of one story, so are 8 and 9; 5 has no links."""
    EDGES = {(0, 1): 0.1, (1, 2): 0.1, (1, 3): 0.5, (2, 6): 0.0, (4, 6): 0.0, (0, 7): 0.2, (4, 7): 0.2, (8, 9): 0.0}
    P_ACC = [0.9, 0.1, 0.2, 0.95, 0.9, 0.1, 0.2, 0.3, 0.1, 0.1]  # below 0.5 = predicted hard

    def setUp(self):
        self.g = nx.Graph(list(self.EDGES))
        self.g.add_node(5)
        for i in self.g:
            self.g.nodes[i]["group"] = 0 if i in (2, 6) else 1 if i in (8, 9) else None
        self.data = Data(und_edge_index=torch.tensor(sorted(self.EDGES)).t(), num_nodes=10)

    def cue(self, memories=None, p_acc=None, broken=None):
        p_acc = torch.tensor(p_acc or self.P_ACC)
        node_probs = torch.stack([p_acc, 1 - p_acc, torch.zeros(10)], 1)
        edges = {**self.EDGES, **(broken or {})}
        return predict_cue(self.g, self.data, node_probs, torch.tensor([edges[e] for e in sorted(edges)]), memories)

    def test_predicted_hard_by_default(self):
        # 1: (1,0) 0.81 beats (1,3) 0.475 although 3 is the likelier accessible one; 7: (7,0) and (7,4) tie -> cue 0
        # 2 and 6 go through the retelling 6 to 4; 5 (no links) and 8, 9 (only a link inside their story) are skipped
        self.assertEqual(self.cue(), {1: (1, 0), 2: (6, 4), 6: (6, 4), 7: (7, 0)})

    def test_link_inside_the_story_is_never_a_cue(self):
        # 2 looks certainly accessible and the link 6-2 certainly works, but 2 is the same memory as 6
        p_acc = list(self.P_ACC)
        p_acc[2] = 0.99
        self.assertEqual(self.cue([6], p_acc, {(4, 6): 0.95}), {6: (2, 1)})

    def test_given_memories(self):
        cues = self.cue([0, 5, 3])
        self.assertEqual(cues, {0: (0, 7), 3: (3, 1)})
        self.assertTrue(all(type(k) is int and type(v) is int for m, pair in cues.items() for k in (m,) for v in pair))


if __name__ == "__main__":
    unittest.main()
