"""CPU training, inference and selection checks for the released baselines."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from baselines.experiment import build, replay, train
from baselines.search import configurations, DATASETS, METHODS, selected, winner
from npcl.data import Dataset
from test_pipeline import fixture


class BaselineTests(unittest.TestCase):
    def test_main_table_scores_ignore_query_primary_edges(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds = Dataset(root / fixture(root), 1)
            primary = ds.split["train_positive"]
            source = int(primary[0, 0])
            full = ds.graph(primary)
            masked = ds.graph(primary[primary[:, 0] != source])
            links = torch.as_tensor(np.column_stack((np.full(len(ds.targets), source), ds.targets)))
            for method in METHODS:
                if method in ("biopathnet", "npcl"):
                    continue
                with self.subTest(method=method), torch.no_grad():
                    c = configurations(method, "CTD")[0]
                    model = build(c, ds, "cpu").eval()
                    def score(g):
                        return model.score_links(model.encode_nodes(g), model.prepare_graph(g),
                                                 torch.tensor([source]), links)
                    torch.testing.assert_close(score(full), score(masked))

    def test_search_manifest_and_selection(self):
        for m in METHODS:
            for d in DATASETS:
                configs = configurations(m, d)
                self.assertEqual(len({tuple(sorted(c.items())) for c in configs}), 30)
                self.assertIn(selected(m, d), range(30))
        scores = dict.fromkeys(range(30), .7)
        scores[13] = scores[24] = .8
        self.assertEqual(winner(scores), 13)
        with self.assertRaises(ValueError):
            winner({0: 1.})

    def test_all_adapters_train_and_reload_on_both_protocols(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rotating in (False, True):
                dataset = fixture(root, rotating)
                for m in METHODS:
                    if m == "npcl":
                        continue  # NPCL is exercised in test_pipeline.
                    with self.subTest(dataset=dataset, method=m):
                        c = configurations(m, "NoncoRNA" if rotating else "CTD")[0]
                        c.update(dataset=dataset, width=8, depth=2, epochs=1, min_epochs=1)
                        output = root / "runs" / m
                        row = train(c, root, output, 1, "cpu")
                        metrics = row["test"]
                        self.assertEqual(set(metrics), {"AUROC", "AP", "MCC", "MRR", "Hits10"})
                        self.assertTrue(all(np.isfinite(v) for v in metrics.values()))
                        again = replay(c, root, 1, "cpu", output / dataset / "fold1" / "best.pt")
                        for key in metrics:
                            self.assertAlmostEqual(metrics[key], again["test"][key], places=7)
