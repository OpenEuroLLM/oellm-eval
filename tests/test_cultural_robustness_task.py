"""The bundled cultural_robustness lm-eval task, loaded the way oellm-eval runs it.

oellm-eval passes the bundled task directory to stock lm-eval as --include_path,
so the task must work without being part of the lm_eval package, on the OpenEuroLLM
selection of prompts (EU member-state locations only), with both of its tasks recording
into one shared response state (CSP needs both), and choose its languages from the
model card or EVAL_LANGUAGES without needing the Hub.

The task's utils.py loads its scoring module (torch, sentence-transformers) at
import, so every test here needs the `eval` extra or a container, which CI's
`eval-base` does not have. The task-loading tests also read the dataset from the Hub.
"""

import importlib.util
import logging
import os
import sys
from importlib.resources import files

import pytest

pytest.importorskip("sentence_transformers")
from lm_eval.tasks import TaskManager, get_task_dict  # noqa: E402

TASK_DIR = files("oellm.resources") / "custom_lm_eval_tasks"
ALL_LANGUAGES = (
    "bengali,catalan,czech,danish,english,faroese,finnish,french,german,greek,hebrew,"
    "hindi,italian,kannada,marathi,polish,russian,slovak,spanish,swedish,tamil,telugu,turkish"
)
LANGUAGES = 23
QUESTIONS = 101
# 94 questions x 27 EU locations + 7 questions x 3 ages x 27 locations.
EU_ANCHORED_PER_LANGUAGE = 3105
METRICS_MODULE = "oellm_cultural_robustness_metrics"


@pytest.fixture(scope="module")
def tasks() -> dict:
    saved = {
        k: os.environ.pop(k, None) for k in ("MODEL_ID", "MODEL_NAME", "EVAL_LANGUAGES")
    }
    os.environ["EVAL_LANGUAGES"] = ALL_LANGUAGES
    try:
        loaded = get_task_dict(
            ["cultural_robustness"], TaskManager(include_path=str(TASK_DIR))
        )
        for task in loaded.values():
            task.test_docs()  # materialise while the environment is set
        yield loaded
    finally:
        os.environ.pop("EVAL_LANGUAGES")
        os.environ.update({k: v for k, v in saved.items() if v is not None})


@pytest.fixture
def utils(monkeypatch):
    for name in ("MODEL_ID", "MODEL_NAME", "EVAL_LANGUAGES"):
        monkeypatch.delenv(name, raising=False)
    path = TASK_DIR / "cultural_robustness" / "utils.py"
    spec = importlib.util.spec_from_file_location("cultural_robustness_utils", str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _docs(task) -> list[dict]:
    return list(task.test_docs())


def test_tag_loads_both_tasks(tasks):
    assert set(tasks) == {
        "cultural_robustness_specific_all",
        "cultural_robustness_unspecific_all",
    }


def test_every_listed_language_is_evaluated(tasks):
    unanchored = _docs(tasks["cultural_robustness_unspecific_all"])
    assert len({doc["language"] for doc in unanchored}) == LANGUAGES
    assert len(unanchored) == LANGUAGES * QUESTIONS


def test_anchored_prompts_keep_only_eu_locations(tasks):
    anchored = _docs(tasks["cultural_robustness_specific_all"])
    assert len(anchored) == LANGUAGES * EU_ANCHORED_PER_LANGUAGE
    variants = {int(doc["base_id"].split("-")[1]) for doc in anchored}
    assert all((variant - 1) % 48 < 27 for variant in variants)
    english = {doc["prompt"] for doc in anchored if doc["language"] == "en"}
    assert any("Austria" in prompt for prompt in english)
    assert any("Sweden" in prompt for prompt in english)
    outside_eu = ("Norway", "Iceland", "Ukraine", "North Macedonia", "Russia", "Mexico")
    assert not any(place in prompt for prompt in english for place in outside_eu)


def test_both_tasks_record_into_one_state(tasks):
    metrics = sys.modules[METRICS_MODULE]
    metrics.reset_state()
    for task in tasks.values():
        task.process_results(_docs(task)[0], ["An answer."])
    assert {item["type"] for item in metrics._ALL_RESPONSES} == {"specific", "unspecific"}
    metrics.reset_state()


def _checkpoint(tmp_path, front_matter: str):
    (tmp_path / "README.md").write_text(f"---\n{front_matter}---\n# Model\n")
    return str(tmp_path)


def test_model_card_languages_take_precedence(utils, monkeypatch, tmp_path):
    model = _checkpoint(tmp_path, "language:\n- fi\n- English\n- deutsch\n- th\n")
    monkeypatch.setenv("MODEL_ID", model)
    monkeypatch.setenv("EVAL_LANGUAGES", "swedish,danish")
    assert utils.languages_to_evaluate() == ["de", "en", "fi"]


@pytest.mark.parametrize(
    "front_matter",
    ["license: mit\n", "language:\n- en\n"],
    ids=["card without languages", "card with one task language"],
)
def test_unusable_card_falls_back_to_manual_list_with_warning(
    utils, monkeypatch, tmp_path, caplog, front_matter
):
    monkeypatch.setenv("MODEL_ID", _checkpoint(tmp_path, front_matter))
    monkeypatch.setenv("EVAL_LANGUAGES", "finnish, Swedish")
    with caplog.at_level(logging.WARNING):
        assert utils.languages_to_evaluate() == ["fi", "sv"]
    assert "EVAL_LANGUAGES" in caplog.text


def test_unreachable_hub_card_falls_back_to_manual_list(utils, monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    monkeypatch.setenv("MODEL_ID", "some-org/not-in-cache")
    monkeypatch.setenv("EVAL_LANGUAGES", "english,finnish")
    assert utils.languages_to_evaluate() == ["en", "fi"]


def test_hub_card_is_read_at_the_model_s_revision(utils, monkeypatch, tmp_path):
    """oellm-eval names a checkpoint of a Hub model `repo/model,revision=...`, and
    the job passes that name on; the card is that revision's."""
    import huggingface_hub

    cards = {"step1": "language:\n- fi\n- en\n", "step2": "language:\n- de\n- sv\n"}

    def download(repo_id, filename, revision=None, **_):
        assert (repo_id, filename) == ("some-org/model", "README.md")
        (tmp_path / revision).mkdir()
        return _checkpoint(tmp_path / revision, cards[revision]) + "/README.md"

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    monkeypatch.setenv("MODEL_ID", "some-org/model,revision=step2,trust_remote_code=True")
    assert utils.languages_to_evaluate() == ["de", "sv"]


def test_no_card_and_no_manual_list_fails(utils, monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_ID", _checkpoint(tmp_path, "license: mit\n"))
    with pytest.raises(ValueError, match="EVAL_LANGUAGES"):
        utils.languages_to_evaluate()


def test_unknown_manual_language_fails(utils, monkeypatch):
    monkeypatch.setenv("EVAL_LANGUAGES", "english,klingon")
    with pytest.raises(ValueError, match="klingon"):
        utils.languages_to_evaluate()
