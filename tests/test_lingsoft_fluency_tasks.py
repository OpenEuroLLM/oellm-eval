"""The Lingsoft fluency tasks in custom_lm_eval_tasks/lingsoft_fluency."""

import importlib.util
import itertools
from importlib.resources import files

import pytest
import yaml

from oellm.task_groups import _select_tasks

TASK_DIR = files("oellm.resources") / "custom_lm_eval_tasks" / "lingsoft_fluency"
GROUPS = [
    f"lingsoft-fluency-{split}-{form}"
    for split in ("manual", "auto", "broad")
    for form in ("cf", "pairwise")
]
METRICS = (
    "gold_acc",
    "gold_pair_acc",
    "gold_pair_acc_debiased",
    "item_beats_all",
    "item_copeland_acc",
    "first_choice_rate",
)


def test_task_files_match_the_groups():
    """lm-eval finds tasks by name under --include_path, so every task the groups
    schedule needs a task file that loads the matching HF config with its form's
    template, and no task file should exist that no group schedules."""
    tasks = {t.name: t.subset for _suite, t in _select_tasks(GROUPS)}
    task_files = sorted(p for p in TASK_DIR.iterdir() if p.name.endswith(".yaml"))
    assert {p.name.removesuffix(".yaml") for p in task_files} == set(tasks)
    for path in task_files:
        name = path.name.removesuffix(".yaml")
        form = name.rsplit("_", 1)[1]
        assert yaml.safe_load(path.read_text()) == {
            "dataset_name": tasks[name],
            "include": f"_{form}_template_yaml",
            "task": name,
        }


@pytest.fixture(scope="module")
def utils():
    pytest.importorskip("datasets")
    spec = importlib.util.spec_from_file_location(
        "lingsoft_utils_pairwise", str(TASK_DIR / "utils_pairwise.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CANDIDATES = list("ABCDEFG")
GOLD = "C"


def _doc():
    texts = [f"text {c}" for c in CANDIDATES]
    options = "\n".join(f"{c}. {t}" for c, t in zip(CANDIDATES, texts, strict=True))
    return {
        "item_id": "item-1",
        "lang_code": "FI",
        "prompt": f"Pick one.\n\nPassage:\nBefore [BLANK]\n\n{options}",
        "candidate_ids": CANDIDATES,
        "candidate_texts": texts,
        "gold_candidate": GOLD,
    }


def test_process_docs_asks_every_ordered_pair(utils):
    """An item becomes 42 A/B prompts, one per ordered pair of its candidates,
    and the target is the position of the gold candidate when it is shown."""
    import datasets

    rows = list(utils.process_docs(datasets.Dataset.from_list([_doc()])))
    assert {(r["first"], r["second"]) for r in rows} == set(
        itertools.permutations(CANDIDATES, 2)
    )
    assert len(rows) == 42
    for r in rows:
        assert r["prompt"] == (
            "Pick one.\n\nPassage:\nBefore [BLANK]"
            f"\n\nA. text {r['first']}\nB. text {r['second']}\nAnswer:"
        )
        assert r["choices"] == [" A", " B"]
        if GOLD in (r["first"], r["second"]):
            assert r["target"] == (0 if r["first"] == GOLD else 1)


def _scores(utils, prefer_a, quality):
    """Every metric for one item, from a model whose log-likelihood margin of
    " A" over " B" is ``prefer_a`` plus the quality difference of the two texts."""
    import datasets

    streams = {m: [] for m in METRICS}
    for row in utils.process_docs(datasets.Dataset.from_list([_doc()])):
        margin = prefer_a + quality[row["first"]] - quality[row["second"]]
        result = utils.process_results(row, [(margin, False), (0.0, False)])
        assert set(result) == set(METRICS)
        for m in METRICS:
            streams[m].append(result[m])
    return {m: getattr(utils, f"agg_{m}")(streams[m]) for m in METRICS}


def test_aggregations_reward_a_model_that_ranks_gold_first(utils):
    quality = {c: float(i) for i, c in enumerate(CANDIDATES)}
    quality[GOLD] = 10.0
    scores = _scores(utils, prefer_a=0.0, quality=quality)
    assert scores == {
        "gold_acc": 1.0,
        "gold_pair_acc": 1.0,
        "gold_pair_acc_debiased": 1.0,
        "item_beats_all": 1.0,
        "item_copeland_acc": 1.0,
        "first_choice_rate": 0.5,
    }


def test_aggregations_give_position_bias_no_credit(utils):
    """A model that always answers " A" ties every pair once both orders are
    averaged: Copeland splits the item seven ways and no gold pair is won."""
    scores = _scores(utils, prefer_a=1.0, quality=dict.fromkeys(CANDIDATES, 0.0))
    assert scores["item_copeland_acc"] == pytest.approx(1 / 7)
    assert scores["item_beats_all"] == 0.0
    assert scores["gold_pair_acc"] == 0.0
    assert scores["gold_pair_acc_debiased"] == 0.0
    assert scores["first_choice_rate"] == 1.0


def test_debiasing_recovers_a_preference_hidden_by_position_bias(utils):
    """A strong " A" bias makes the model answer A in every pair, so gold never
    wins both orders, but the order-averaged preference still ranks gold first."""
    quality = dict.fromkeys(CANDIDATES, 0.0)
    quality[GOLD] = 0.1
    scores = _scores(utils, prefer_a=1.0, quality=quality)
    assert scores["gold_pair_acc"] == 0.0
    assert scores["gold_pair_acc_debiased"] == 1.0
    assert scores["item_copeland_acc"] == 1.0
    assert scores["first_choice_rate"] == 1.0
