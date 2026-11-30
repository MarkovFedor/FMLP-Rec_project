import csv
import json
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class ExperimentTests(unittest.TestCase):
    def test_grid_exactly_covers_plan(self):
        from scripts.run_experiments import grid
        configs = grid()
        self.assertEqual(len(configs), 16)
        self.assertEqual(len({tuple(sorted(c.items())) for c in configs}), 16)
        self.assertEqual({c['hidden_size'] for c in configs}, {64, 128})
        self.assertEqual({c['num_hidden_layers'] for c in configs}, {2, 4})
        self.assertEqual({c['max_seq_length'] for c in configs}, {50, 200})
        self.assertEqual({c['lr'] for c in configs}, {0.001, 0.0005})

    def test_selection_uses_validation_and_requires_complete_grid(self):
        from scripts.run_experiments import grid, select_best
        configs = grid()
        records = [{'config': c, 'validation': {'MRR': i / 100},
                    'test': {'MRR': 1 - i / 100}} for i, c in enumerate(configs)]
        self.assertEqual(select_best(records), records[-1])
        with self.assertRaises(ValueError):
            select_best(records[:-1])

    def test_csv_keeps_sampled_and_full_separate(self):
        from scripts.run_experiments import append_result
        with tempfile.TemporaryDirectory() as tmp:
            sampled = Path(tmp) / 'runs.csv'
            full = Path(tmp) / 'full_sort.csv'
            metrics = {'HIT@1': .1, 'NDCG@1': .1, 'HIT@5': .3, 'NDCG@5': .2,
                       'HIT@10': .5, 'NDCG@10': .3, 'MRR': .25}
            result = {'test': metrics, 'epoch_time': 1.2}
            append_result(sampled, 'FMLPRec', 'Beauty', 42,
                          {'hidden_size': 64, 'num_hidden_layers': 2,
                           'max_seq_length': 50, 'lr': .001}, result, 'abc')
            with sampled.open() as source:
                rows = list(csv.DictReader(source))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['noise'], '0')
            self.assertEqual(rows[0]['MRR'], '0.25')
            self.assertFalse(full.exists())
            append_result(sampled, 'FMLPRec', 'Beauty', 42,
                          {'hidden_size': 64, 'num_hidden_layers': 2,
                           'max_seq_length': 50, 'lr': .001}, result, 'abc')
            with sampled.open() as source:
                self.assertEqual(len(list(csv.DictReader(source))), 1)

    def test_dry_run_covers_all_sweeps_without_creating_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            command = [sys.executable, str(ROOT / 'scripts/run_experiments.py'), '--dry_run',
                       '--work_dir', str(Path(tmp) / 'work'),
                       '--results_dir', str(Path(tmp) / 'results')]
            output = subprocess.check_output(command, text=True)
            self.assertEqual(output.count('--validation_only'), 64)
            self.assertEqual(output.count('--no_filters'), 32)
            self.assertFalse((Path(tmp) / 'work').exists())
            self.assertFalse((Path(tmp) / 'results').exists())

    def test_final_refuses_pending_configs(self):
        from argparse import Namespace
        from scripts.run_experiments import Experiments
        with tempfile.TemporaryDirectory() as tmp:
            best = Path(tmp) / 'best.json'
            best.write_text('{"status": "pending"}')
            experiments = Experiments(Namespace(work_dir=Path(tmp), results_dir=Path(tmp),
                                                 dry_run=True, best_file=best))
            with self.assertRaisesRegex(ValueError, 'No selected configs'):
                experiments.load_best()

    def test_reference_can_resume_when_other_dataset_becomes_available(self):
        from argparse import Namespace
        from scripts.run_experiments import Experiments, grid
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            args = Namespace(work_dir=tmp / 'work', results_dir=tmp / 'results', dry_run=True,
                             data_dir=tmp, epochs=1, patience=1, batch_size=128, no_cuda=True)
            experiment = Experiments(args)
            args.dry_run = False
            experiment.data_hashes = {'Beauty.txt': 'a', 'Beauty_sample.txt': 'b'}
            def training(command, **kwargs):
                # Simulate only the expensive training boundary; exercise actual persistence/reuse.
                result_path = Path(command[command.index('--result_file') + 1])
                checkpoint = result_path.parent / 'model.pt'
                checkpoint.write_bytes(b'checkpoint')
                result_path.write_text(json.dumps({'checkpoint': str(checkpoint)}))
            with patch('scripts.run_experiments.subprocess.run', side_effect=training) as process:
                first = experiment.run('baseline', 'FMLPRec', 'Beauty', grid()[0], 42)
                experiment.data_hashes.update({'ML-1M.txt': 'c', 'ML-1M_sample.txt': 'd'})
                self.assertEqual(first, experiment.run('baseline', 'FMLPRec', 'Beauty', grid()[0], 42))
                self.assertEqual(process.call_count, 1)


class TrainingIntegrationTests(unittest.TestCase):
    def test_train_validate_only_then_sampled_and_full_evaluate(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data = tmp / 'data'
            data.mkdir()
            # At least 100 unseen objects; no test results from this fixture are research results.
            histories = [[(u + j) % 120 + 1 for j in range(5)] for u in range(120)]
            for suffix in ('', '_sample'):
                with (data / f'Tiny{suffix}.txt').open('w') as f:
                    for u, seq in enumerate(histories, 1):
                        items = seq if not suffix else [i for i in range(1, 121) if i not in seq][:99]
                        f.write(' '.join(map(str, [u] + items)) + '\n')
            for model_flag in ([], ['--no_filters']):
                output = tmp / ('sas' if model_flag else 'fmlp')
                result_path = output / 'result.json'
                command = [sys.executable, str(ROOT / 'main.py'), '--data_dir', str(data) + '/',
                           '--data_name', 'Tiny', '--output_dir', str(output), '--no_cuda',
                           '--hidden_size', '8', '--num_hidden_layers', '1', '--max_seq_length', '4',
                           '--batch_size', '128', '--epochs', '1', '--seed', '42',
                           '--result_file', str(result_path)] + model_flag
                subprocess.run(command + ['--validation_only'], check=True, capture_output=True)
                result = json.loads(result_path.read_text())
                self.assertIsNone(result['test'])
                self.assertGreater(result['epoch_time'], 0)
                self.assertEqual(result['best_epoch'], 0)
                checkpoint = Path(result['checkpoint'])
                self.assertTrue(checkpoint.is_file())
                for full in ([], ['--full_sort']):
                    subprocess.run(command + ['--do_eval', '--load_model', checkpoint.stem] + full,
                                   check=True, capture_output=True)
                    evaluated = json.loads(result_path.read_text())
                    self.assertEqual(evaluated['protocol'], 'full_sort' if full else 'sampled99')
                    self.assertEqual(set(evaluated['test']),
                                     {'HIT@1', 'NDCG@1', 'HIT@5', 'NDCG@5', 'HIT@10', 'NDCG@10', 'MRR'})
                    self.assertTrue(all(0 <= v <= 1 for v in evaluated['test'].values()))

    def test_full_ranking_excludes_padding_and_seen_even_with_negative_scores(self):
        import numpy as np
        from trainers import full_sort_ranks
        scores = np.array([[100., 99., -3., -2., -4.]])
        seen = np.array([[0, 1, 0, 0, 0]], dtype=bool)
        np.testing.assert_array_equal(full_sort_ranks(scores, seen, np.array([2])), [1])
        # A repeated target is still eligible, and ties use ascending item id.
        np.testing.assert_array_equal(full_sort_ranks(
            np.array([[100., -2., -2., -3.]]),
            np.array([[0, 0, 1, 0]], dtype=bool), np.array([2])), [1])


if __name__ == '__main__':
    unittest.main()
