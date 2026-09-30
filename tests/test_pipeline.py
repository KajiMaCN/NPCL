"""Small CPU regression tests; no research repository, GPU or network needed."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from npcl.data import Dataset, Graph, pair_set
from npcl.engine import make_model, predict, train
from npcl.metrics import filtered_ranks, select_threshold
from npcl.model import NPCL
from npcl.protocol import make_classification_pairs


def fixture(root, rotating=False):
    name = "NoncoRNA" if rotating else "Toy"
    folder = root / name
    folder.mkdir()
    ns, nt, nm = 6, 6, 3
    tr = np.asarray([(s, (s + k) % nt) for s in range(ns) for k in (0, 1)], np.int64)
    held = np.asarray([(s, (s + 2) % nt) for s in range(ns)], np.int64)
    va, te = held[:3], held[3:]
    all_positive = np.concatenate((tr, va, te))
    evidence = np.asarray([(s, t, (s + t) % nm) for s, t in all_positive], np.int64)
    known = pair_set(all_positive)
    degree = np.bincount(tr[:, 1], minlength=nt)
    vl, vy = make_classification_pairs(va, known, nt, degree, 19)
    tl, ty = make_classification_pairs(te, known, nt, degree, 20, pair_set(vl[vy == 0]))

    def gp(p):
        p = p.copy()
        p[:, 1] += ns
        return p

    x = (
        np.random.default_rng(4)
        .normal(size=(ns + nt + nm, 2761 if rotating else 8))
        .astype(np.float32)
    )
    data = dict(
        x=x,
        node_type=np.repeat([0, 1, 2], [ns, nt, nm]),
        node_ids=np.asarray([str(i) for i in range(ns + nt + nm)]),
        positive=gp(all_positive),
    )
    split = dict(
        train_positive=gp(tr),
        validation_positive=gp(va),
        test_positive=gp(te),
        validation_links=gp(vl),
        validation_labels=vy,
        test_links=gp(tl),
        test_labels=ty,
    )
    if rotating:
        evidence[:, 1] += ns
        evidence[:, 2] += ns + nt
        data["evidence"] = evidence
        split["assignment"] = np.arange(len(tr), dtype=np.int64) % 4
    else:
        data.update(
            support_left=np.asarray(
                [(s, ns + nt + m) for s in range(ns) for m in range(nm)], np.int64
            ),
            support_right=np.asarray(
                [(ns + t, ns + nt + m) for t in range(nt) for m in range(nm)], np.int64
            ),
        )
        al, ay = make_classification_pairs(
            tr, known, nt, degree, 32, pair_set(np.concatenate((vl, tl)))
        )
        split.update(train_links=gp(al), train_labels=ay)
    np.savez_compressed(folder / "data.npz", **data)
    np.savez_compressed(folder / "fold1.npz", **split)
    return name


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_tie_ranking(self):
        rr, hits = filtered_ranks(np.zeros(12), np.r_[1, np.zeros(11)])
        self.assertAlmostEqual(rr[0], float(np.mean(1 / np.arange(1, 13))))
        self.assertAlmostEqual(hits[0], 10 / 12)

    def test_validation_threshold(self):
        self.assertGreater(
            select_threshold(np.asarray([0, 1]), np.asarray([-2.0, 2.0])), 0.5
        )

    def test_empty_graph(self):
        graph = Graph(
            torch.randn(3, 8),
            torch.tensor([0, 1, 2]),
            torch.empty(2, 0, dtype=torch.long),
            torch.empty(0, dtype=torch.long),
        )
        model = NPCL(8, 8, 4, 0.0)
        score = model.score_links(
            model.encode_nodes(graph),
            model.prepare_graph(graph),
            torch.tensor([0]),
            torch.tensor([[0, 1]]),
        )
        self.assertTrue(torch.isfinite(score).all())
        self.assertTrue(all(p.requires_grad for p in model.parameters()))

    def test_training_and_prediction(self):
        for rotating in (False, True):
            with (
                self.subTest(rotating=rotating),
                tempfile.TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                data_root = root / "data"
                data_root.mkdir()
                name = fixture(data_root, rotating)
                config = dict(
                    dataset=name,
                    seed=42,
                    epochs=1,
                    min_epochs=1,
                    patience=2,
                    hidden_dim=8,
                    communication_rank=4,
                    dropout=0.0,
                    lr=0.001,
                    weight_decay=0.0001,
                    eval_source_batch_size=2,
                )
                if rotating:
                    config["attribute_rank"] = 4
                else:
                    config["source_batch_size"] = 2
                ds = Dataset(data_root / name, 1)
                safe = pair_set(np.concatenate(list(ds.safe_negatives.values())))
                self.assertFalse(safe & ds.known)
                self.assertFalse(safe & ds.heldout)
                graph = ds.graph(ds.split["train_positive"])
                self.assertEqual(
                    pair_set(graph.edge_index[:, graph.edge_type == 0].T.numpy()),
                    pair_set(ds.split["train_positive"]),
                )
                if rotating:
                    structure = ds.split["train_positive"][ds.split["assignment"] != 0]
                    g = ds.graph(structure)
                    selected = ds.data["evidence"][
                        [
                            tuple(r[:2]) in pair_set(structure)
                            for r in ds.data["evidence"]
                        ]
                    ]
                    self.assertEqual(
                        pair_set(g.edge_index[:, g.edge_type == 2].T.numpy()),
                        pair_set(selected[:, [0, 2]]),
                    )
                result = train(config, data_root, root / "runs", 1)
                self.assertTrue(all(np.isfinite(v) for v in result["test"].values()))
                path = root / "runs" / name / "fold1" / "best.pt"
                checkpoint = torch.load(path, map_location="cpu", weights_only=True)
                self.assertEqual(checkpoint["hashes"], ds.hashes)
                model = make_model(ds, config, "cpu")
                model.load_state_dict(checkpoint["model_state"], strict=True)
                g = ds.graph(ds.split["train_positive"])
                p = model.prepare_graph(g)
                pairs = ds.split["test_links"]
                a = predict(model, g, p, pairs, 1)
                b = predict(model, g, p, pairs, 3)
                np.testing.assert_allclose(a, b, atol=1e-5)
                with np.load(
                    root / "runs" / name / "fold1" / "predictions.npz"
                ) as archive:
                    np.testing.assert_allclose(archive["test_logits"], a, atol=1e-5)
                with self.assertRaises(FileExistsError):
                    train(config, data_root, root / "runs", 1)


if __name__ == "__main__":
    unittest.main()
