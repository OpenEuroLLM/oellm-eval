"""Run the lm-eval CLI with oellm-eval's bundled model classes registered.

lm-eval builds the model before it reads any task files, so a model class cannot
be registered from a task directory passed with --include_path. The sbatch
template runs this script instead of ``python -m lm_eval`` for tasks that need a
model other than ``hf``; it takes the same arguments.
"""

import importlib.util
import sys
from pathlib import Path

for path in sorted(Path(__file__).parent.glob("*.py")):
    name = f"oellm_lm_eval_model_{path.stem}"
    if path.name == Path(__file__).name or name in sys.modules:
        continue  # each model class may be registered only once per process
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)

from lm_eval.__main__ import cli_evaluate  # noqa: E402

if __name__ == "__main__":
    cli_evaluate()
