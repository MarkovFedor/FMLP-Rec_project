import ast
import contextlib
import io
import os
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

NOTEBOOK = Path(__file__).resolve().parents[1] / 'notebooks/train.ipynb'

class ColabLauncherTest(unittest.TestCase):
    def setUp(self):
        notebook = json.loads(NOTEBOOK.read_text())
        source = '\n'.join(''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type'] == 'code')
        tree = ast.parse(source)
        definitions = [node for node in tree.body
                       if isinstance(node, ast.FunctionDef)
                       or isinstance(node, ast.Import) and all(alias.name in sys.stdlib_module_names for alias in node.names)
                       or isinstance(node, ast.ImportFrom) and node.module in sys.stdlib_module_names]
        namespace = {}
        exec(compile(ast.Module(body=definitions, type_ignores=[]), '<launcher>', 'exec'), namespace)
        self.run_command = namespace['run_training']
        self.status = namespace.get('training_status')

    def test_child_output_reaches_notebook(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.run_command([sys.executable, '-u', '-c', "print('training started')"])
        self.assertIn('training started', output.getvalue())

    def test_child_failure_is_not_reported_as_success(self):
        with self.assertRaises(subprocess.CalledProcessError) as error:
            self.run_command([sys.executable, '-c', 'raise SystemExit(7)'])
        self.assertEqual(error.exception.returncode, 7)

    def test_progress_reads_latest_batch_and_counts_results(self):
        self.assertIsNotNone(self.status, 'Missing progress reader')
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            run = root / 'baseline/FMLPRec/Beauty/seed42'
            run.mkdir(parents=True)
            (run / 'console.log').write_text('model parameters\rRecommendation EP_train:3: 50% 10/20\rRecommendation EP_train:3: 75% 15/20\n')
            (run / 'result.json').write_text('{}')
            (run / 'manifest.json').write_text('{}')
            status = self.status(root)
            self.assertIn('baseline/FMLPRec/Beauty/seed42', status)
            self.assertIn('75% 15/20', status)
            self.assertIn('Сохранено результатов: 1', status)

    def test_monitor_updates_while_child_runs_and_stops_after_exit(self):
        updates = []
        children = []
        real_popen = subprocess.Popen
        def start(*args, **kwargs):
            child = real_popen(*args, **kwargs)
            children.append(child)
            return child
        def update(status):
            updates.append((status, children[0].poll()))
        handle = SimpleNamespace(update=update)
        ipython_display = SimpleNamespace(display=lambda *a, **k: handle, Pretty=lambda text: text)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'console.log').write_text('Recommendation EP_train:2: 75% 15/20')
            modules = {'IPython': SimpleNamespace(), 'IPython.display': ipython_display}
            with patch.dict(sys.modules, modules), patch('subprocess.Popen', side_effect=start):
                self.run_command(
                    [sys.executable, '-c', 'import time; time.sleep(0.15)'],
                    checkpoint_dir=root, progress_interval=0.01,
                )
        self.assertTrue(any('75% 15/20' in status and code is None for status, code in updates))
        self.assertEqual(children[0].poll(), 0)

    def test_progress_before_first_log(self):
        self.assertIsNotNone(self.status, 'Missing progress reader')
        with tempfile.TemporaryDirectory() as folder:
            self.assertIn('Ожидаем', self.status(Path(folder)))

    def test_progress_uses_newest_log(self):
        self.assertIsNotNone(self.status, 'Missing progress reader')
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name, timestamp in [('old', 1), ('new', 2)]:
                run = root / name
                run.mkdir()
                log = run / 'console.log'
                log.write_text(name)
                os.utime(log, (timestamp, timestamp))
            self.assertIn('new', self.status(root))
            self.assertNotIn('old', self.status(root))

    @unittest.skipUnless(hasattr(os, 'killpg'), 'Colab process groups require POSIX')
    def test_interrupt_stops_child(self):
        children = []
        real_popen = subprocess.Popen
        def start(*args, **kwargs):
            child = real_popen(*args, **kwargs)
            children.append(child)
            return child
        with patch('subprocess.Popen', side_effect=start):
            with patch('builtins.print', side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    self.run_command([sys.executable, '-u', '-c', "import time; print('started'); time.sleep(20)"])
        self.assertIsNotNone(children[0].poll())
        self.assertNotEqual(children[0].returncode, 0)

if __name__ == '__main__':
    unittest.main()
