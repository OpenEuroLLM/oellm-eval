"""The bundled LongPPL pieces work outside the lm_eval package.

oellm-eval runs stock lm-eval: the `longppl_hf` model class is registered by
custom_lm_eval_models/run_lm_eval.py, and the task code is loaded from the
--include_path directory, where package-relative imports do not resolve.
"""

import importlib.util
import math
import sys
from importlib.resources import files

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

RESOURCES = files("oellm.resources")


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _launcher():
    return _load(RESOURCES / "custom_lm_eval_models" / "run_lm_eval.py", "run_lm_eval")


def test_launcher_registers_longppl_model_once():
    from lm_eval.api.registry import get_model

    launcher = _launcher()
    _launcher()  # loading it again must not re-register (lm-eval would raise)
    assert launcher.cli_evaluate  # importing it must not start the CLI
    assert get_model("longppl_hf").__name__ == "LongPPLHFModel"


def test_task_scores_key_tokens_from_per_token_losses():
    """LongPPL = exp(token-weighted mean loss over tokens inside key spans)."""
    _launcher()
    model = sys.modules["oellm_lm_eval_model_longppl_hf"]
    task = _load(
        RESOURCES / "custom_lm_eval_tasks" / "crosslingual_longppl" / "task.py",
        "crosslingual_longppl_task",
    )
    # Tokens:            "aa"   " bb"  " cc"  " dd"
    offsets = [(0, 2), (2, 5), (5, 8), (8, 11)]
    losses = [0.5, 2.0, 4.0, 1.0]
    doc = {"text": "aa bb cc dd", "key_char_spans": [[2, 8]]}  # contains " bb" and " cc"
    result = model.RichLoglikelihood(-sum(losses), losses=losses, offset_mapping=offsets)

    scores = task.process_results(doc, [result])

    assert scores["longppl"] == (pytest.approx(3.0), 2)
    assert scores["key_span_coverage"] == 1.0
    second_doc = (1.0, 2)
    assert task.longppl_agg([scores["longppl"], second_doc]) == pytest.approx(
        math.exp(2.0)
    )


def test_task_refuses_results_without_per_token_losses():
    task = _load(
        RESOURCES / "custom_lm_eval_tasks" / "crosslingual_longppl" / "task.py",
        "crosslingual_longppl_task_plain",
    )
    with pytest.raises(RuntimeError, match="longppl_hf"):
        task.process_results({"text": "aa", "key_char_spans": [[0, 2]]}, [-1.5])


# 1024-token context, a fast tokenizer and no BOS token in its defaults.
TINY_MODEL = "sshleifer/tiny-gpt2"


def _longppl_model(extra_args: str = ""):
    """Build longppl_hf the way a job does: the registry's model args, then
    LM_EVAL_MODEL_ARGS appended when scheduling."""
    from lm_eval.api.registry import get_model

    from oellm.task_groups import _build_task_lm_eval_model_map

    _launcher()
    model, model_args = _build_task_lm_eval_model_map()["crosslingual_longppl_fi"]
    args = f"pretrained={TINY_MODEL},device=cpu,dtype=float32,{model_args}"
    return get_model(model).create_from_arg_string(
        args + (f",{extra_args}" if extra_args else "")
    )


def test_model_with_a_shorter_context_is_refused():
    with pytest.raises(ValueError, match="native context window"):
        _longppl_model()


def test_override_lets_a_short_context_model_run_with_per_token_losses():
    """LM_EVAL_MODEL_ARGS wins over the registry's max_length, and scoring works
    with HFLM's default add_bos_token=None (the fork crashed on it)."""
    from lm_eval.api.instance import Instance

    model = _longppl_model("max_length=1024")
    request = Instance(
        request_type="loglikelihood_rolling",
        doc={},
        arguments=("The cat sat on the mat.",),
        idx=0,
    )

    (result,) = model.loglikelihood_rolling([request])

    assert model.max_length == 1024
    assert len(result.losses) == len(result.offset_mapping) > 0
    assert float(result) == pytest.approx(-sum(result.losses), abs=1e-4)
