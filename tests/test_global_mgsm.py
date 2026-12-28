"""Global-MGSM answer extraction and scoring across localized tasks."""

from importlib.resources import files

import pytest

TASK_DIR = files("oellm.resources") / "custom_lm_eval_tasks" / "global_mgsm"


@pytest.mark.parametrize(
    "path", sorted(TASK_DIR.glob("global_mgsm_*.yaml")), ids=lambda p: p.stem
)
def test_global_mgsm_exact_match(path):
    pytest.importorskip("lm_eval")
    from datasets import Dataset
    from lm_eval.api.instance import Instance
    from lm_eval.api.task import ConfigurableTask
    from lm_eval.tasks._yaml_loader import load_yaml

    doc = {"instruction": "Give an integer", "question": "9+9?", "answer": "18"}

    class LocalTask(ConfigurableTask):
        def download(self, *args, **kwargs):
            self.dataset = {"test": Dataset.from_list([doc])}

    task = LocalTask(config=load_yaml(path))
    for response, target, expected in [
        ("18", "18", 1),
        ("-18", "18", 0),
        ("−18", "18", 0),
        ("1.8", "18", 0),
        ("1,8", "18", 0),
        ("19", "18", 0),
        ("$18.", "18", 1),
        ("18.", "18", 1),
        ("18...", "18", 1),
        ("18, because 9+9=18, as asked", "18", 1),
        ("1,234, as shown", "1234", 1),
        ("1,234", "1234", 1),
        ("1.234", "1234", 1),
        ("1,234,567.", "1234567", 1),
    ]:
        example = dict(doc, answer=target)
        req = Instance("generate_until", example, (), 0, resps=["Answer: " + response])
        task._instances = [req]
        task.apply_filters()
        answer = req.filtered_resps["flexible-extract"]
        assert task.process_results(example, [answer])["exact_match"] == expected, (
            response
        )
