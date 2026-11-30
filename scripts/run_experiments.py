"""Participant 2: validation search, three-seed comparison, and full ranking.

Only the standard library is imported here, so --dry_run works without PyTorch.
"""
import argparse
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (42, 43, 44)
MODELS = ('FMLPRec', 'SASRec')
DATASETS = ('Beauty', 'ML-1M')
METRICS = ('HIT@1', 'HIT@5', 'NDCG@5', 'HIT@10', 'NDCG@10', 'MRR')
FIELDS = ['model', 'dataset', 'noise', 'seed', 'hidden_size', 'layers', 'max_len',
          *METRICS, 'epoch_time', 'commit']


def grid():
    return [dict(zip(('hidden_size', 'num_hidden_layers', 'max_seq_length', 'lr'), values))
            for values in itertools.product((64, 128), (2, 4), (50, 200), (.001, .0005))]


def select_best(records):
    expected = {tuple(sorted(c.items())) for c in grid()}
    actual = {tuple(sorted(r['config'].items())) for r in records}
    if len(records) != 16 or actual != expected:
        raise ValueError('Selection requires all 16 validation configurations')
    return max(records, key=lambda r: r['validation']['MRR'])


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def append_result(path, model, dataset, seed, config, result, commit):
    """Upsert completed test results; caller chooses sampled/full destination."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    row = dict(model=model, dataset=dataset, noise=0, seed=seed,
               hidden_size=config['hidden_size'], layers=config['num_hidden_layers'],
               max_len=config['max_seq_length'], epoch_time=result['epoch_time'], commit=commit)
    row.update({m: result['test'][m] for m in METRICS})
    rows = []
    if path.exists():
        with path.open(newline='') as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != FIELDS:
                raise ValueError(f'Unexpected CSV schema: {path}')
            rows = list(reader)
    key = ('model', 'dataset', 'noise', 'seed')
    rows = [r for r in rows if any(str(r[k]) != str(row[k]) for k in key)]
    rows.append(row)
    with path.with_suffix('.csv.tmp').open('w', newline='') as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    path.with_suffix('.csv.tmp').replace(path)


def fingerprint():
    digest = hashlib.sha256()
    for name in ('main.py', 'trainers.py', 'models.py', 'modules.py', 'datasets.py',
                 'utils.py', 'scripts/run_experiments.py'):
        digest.update((ROOT / name).read_bytes())
    return digest.hexdigest()


class Experiments:
    def __init__(self, args):
        self.args = args
        self.work = args.work_dir.resolve()
        self.results = args.results_dir.resolve()
        self.commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
        self.code = fingerprint()
        self.data_hashes = {}
        if not args.dry_run:
            datasets = ('Beauty',) if args.phase == 'reference' else DATASETS
            if args.phase == 'table':
                datasets = ()
            for dataset in datasets:
                for suffix in ('', '_sample'):
                    path = args.data_dir / f'{dataset}{suffix}.txt'
                    if not path.is_file():
                        raise FileNotFoundError(f'{path}: run python scripts/get_ml1m.py first')
                    self.data_hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()

    def run(self, phase, model, dataset, config, seed, *, full=False, checkpoint=None):
        tag = (f'h{config["hidden_size"]}-l{config["num_hidden_layers"]}'
               f'-n{config["max_seq_length"]}-lr{config["lr"]}-s{seed}')
        folder = self.work / phase / model / dataset / tag
        result_path = folder / 'result.json'
        command = [sys.executable, str(ROOT / 'main.py'), '--data_dir',
                   str(self.args.data_dir.resolve()) + '/', '--output_dir', str(folder),
                   '--data_name', dataset, '--seed', str(seed), '--epochs', str(self.args.epochs),
                   '--patience', str(self.args.patience), '--batch_size', str(self.args.batch_size),
                   '--result_file', str(result_path)]
        for key, value in config.items():
            command += [f'--{key}', str(value)]
        if model == 'SASRec':
            command += ['--no_filters']
        if self.args.no_cuda:
            command += ['--no_cuda']
        if phase == 'sweep':
            command += ['--validation_only']
        if full:
            command += ['--full_sort']
        if checkpoint:
            command += ['--do_eval', '--load_model', 'selected']
        manifest = dict(command=command, code_sha256=self.code, commit=self.commit,
                        data_sha256={name: self.data_hashes[name] for name in
                                     (f'{dataset}.txt', f'{dataset}_sample.txt')
                                     if name in self.data_hashes},
                        source_checkpoint_sha256=(hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
                                                  if checkpoint and not self.args.dry_run else None))
        if self.args.dry_run:
            print(' '.join(command))
            return None
        manifest_path = folder / 'manifest.json'
        if result_path.exists():
            if not manifest_path.exists() or json.loads(manifest_path.read_text()) != manifest:
                raise ValueError(f'Stale run at {folder}; use a new --work_dir')
            result = json.loads(result_path.read_text())
            if not Path(result['checkpoint']).is_file():
                raise FileNotFoundError(result['checkpoint'])
            return result
        folder.mkdir(parents=True, exist_ok=True)
        if checkpoint:
            shutil.copy2(checkpoint, folder / 'selected.pt')
        write_json(manifest_path, manifest)
        environment = os.environ.copy()
        environment['PYTHONHASHSEED'] = str(seed)
        with (folder / 'console.log').open('w') as console:
            print(f'{phase}: {model} {dataset} {tag}', flush=True)
            subprocess.run(command, cwd=ROOT, env=environment, stdout=console,
                           stderr=subprocess.STDOUT, check=True)
        return json.loads(result_path.read_text())

    def reference(self):
        config = grid()[0]
        reference = self.run('reference', 'FMLPRec', 'Beauty', config, 42,
                             checkpoint=ROOT / 'output/FMLPRec-Beauty-4eval.pt')
        if reference:
            write_json(self.results / 'reference.json', reference)
        runs = []
        for seed in SEEDS:
            result = self.run('baseline', 'FMLPRec', 'Beauty', config, seed)
            if result:
                runs.append(result)
                append_result(self.results / 'beauty_reference.csv', 'FMLPRec', 'Beauty',
                              seed, config, result, self.commit)
        if runs:
            summary = {'seeds': list(SEEDS), 'config': config, 'metrics': {}}
            for metric, target in (('HIT@10', .4935), ('NDCG@10', .3317)):
                values = [r['test'][metric] for r in runs]
                mean = statistics.mean(values)
                summary['metrics'][metric] = dict(mean=mean, std=statistics.stdev(values),
                                                  paper_reference=target, delta=mean - target,
                                                  supplied_checkpoint=reference['test'][metric])
            write_json(self.results / 'beauty_reference_summary.json', summary)

    def sweep(self):
        best = dict(status='pending', selection_metric='validation.MRR', tuning_seed=42,
                    seeds=list(SEEDS), code_sha256=self.code, data_sha256=self.data_hashes,
                    commit=self.commit, epochs=self.args.epochs, patience=self.args.patience,
                    batch_size=self.args.batch_size, models={})
        for dataset in DATASETS:
            best['models'][dataset] = {}
            for model in MODELS:
                records = []
                for config in grid():
                    result = self.run('sweep', model, dataset, config, 42)
                    if result:
                        records.append(dict(config=config, validation=result['validation'],
                                            checkpoint=result['checkpoint']))
                if records:
                    best['models'][dataset][model] = select_best(records)
        if not self.args.dry_run:
            best['status'] = 'selected'
            write_json(self.args.best_file, best)

    def load_best(self):
        best = json.loads(self.args.best_file.read_text())
        if best.get('status') != 'selected':
            raise ValueError('No selected configs: run --phase sweep first')
        expected = (self.code, self.data_hashes, self.args.epochs, self.args.patience,
                    self.args.batch_size)
        actual = (best.get('code_sha256'), best.get('data_sha256'), best.get('epochs'),
                  best.get('patience'), best.get('batch_size'))
        if not self.args.dry_run and actual != expected:
            raise ValueError('Best configs do not match code/data/training settings; rerun sweep in a new work_dir')
        return best

    def final(self, full=False):
        best = self.load_best()
        for dataset in (('ML-1M',) if full else DATASETS):
            for model in MODELS:
                config = best['models'][dataset][model]['config']
                for seed in SEEDS:
                    trained = self.run('final', model, dataset, config, seed)
                    if full:
                        evaluated = self.run('full_sort', model, dataset, config, seed, full=True,
                                             checkpoint=trained['checkpoint'] if trained else 'DRY_RUN.pt')
                        if evaluated:
                            evaluated['epoch_time'] = trained['epoch_time']
                        result = evaluated
                    else:
                        result = trained
                    if result:
                        append_result(self.results / ('full_sort.csv' if full else 'runs.csv'),
                                      model, dataset, seed, config, result, self.commit)

    def table(self):
        path = self.results / 'runs.csv'
        if not path.exists():
            raise ValueError('No final results yet')
        with path.open(newline='') as f:
            rows = list(csv.DictReader(f))
        lines = ['# FMLP-Rec vs SASRec', '',
                 'Тест: правильный объект + 99 фиксированных негативов. Среднее ± выборочное std (3 сида).', '',
                 '| Датасет | Модель | HIT@1 | HIT@5 | NDCG@5 | HIT@10 | NDCG@10 | MRR | Эпоха, с |',
                 '|---|---|---|---|---|---|---|---|---|']
        for dataset in DATASETS:
            for model in MODELS:
                group = [r for r in rows if r['dataset'] == dataset and r['model'] == model and r['noise'] == '0']
                if len(group) != 3 or {int(r['seed']) for r in group} != set(SEEDS):
                    raise ValueError(f'Need three completed seeds for {dataset}/{model}')
                values = []
                for metric in (*METRICS, 'epoch_time'):
                    data = [float(r[metric]) for r in group]
                    values.append(f'{statistics.mean(data):.4f} ± {statistics.stdev(data):.4f}')
                lines.append('| ' + ' | '.join([dataset, model, *values]) + ' |')
        (self.results / 'comparison.md').write_text('\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('all', 'reference', 'sweep', 'final', 'full_sort', 'table'), default='all')
    parser.add_argument('--data_dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--work_dir', type=Path, default=ROOT / 'output/stage-2')
    parser.add_argument('--results_dir', type=Path, default=ROOT / 'results')
    parser.add_argument('--best_file', type=Path, default=ROOT / 'configs/best.json')
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--no_cuda', action='store_true')
    parser.add_argument('--dry_run', action='store_true')
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.batch_size) < 1:
        parser.error('epochs, patience and batch_size must be positive')
    try:
        experiments = Experiments(args)
        phases = ('reference', 'sweep', 'final', 'full_sort', 'table') if args.phase == 'all' else (args.phase,)
        for phase in phases:
            if phase == 'full_sort':
                if args.dry_run and args.phase == 'all':
                    print('full_sort: requires selected configs (6 evaluations)')
                else:
                    experiments.final(full=True)
            elif phase in ('final', 'table') and args.dry_run and args.phase == 'all':
                print(f'{phase}: requires completed sweep (12 final tests; 6 full-sort tests)')
            elif phase == 'full_sort' and args.dry_run:
                print('full_sort: requires trained selected configs')
            else:
                getattr(experiments, phase)()
    except (ValueError, FileNotFoundError, subprocess.CalledProcessError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
