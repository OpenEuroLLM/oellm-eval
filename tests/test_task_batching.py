"""Tests for batching lm-eval-harness tasks into one `lm_eval` invocation.

The sbatch template used to run one `lm_eval` per row of ``jobs.csv``, so a
model evaluated on N tasks was loaded from disk and onto the GPU N times. The
template now collapses adjacent rows that share a model, shot count and
lm_eval suite into a single invocation with a comma-separated ``--tasks``
list, and ``schedule_evals`` orders the CSV so those rows sit together.

Two properties matter and are checked here: the ordering has to keep a group
adjacent for the collapse to fire at all, and the collapse must not merge rows
whose ``--num_fewshot`` or suite differ, since both are per-invocation
arguments rather than per-task ones.
"""

import os
import re
import shutil
import subprocess
import sys
from importlib.resources import files
from pathlib import Path
from string import Template
from unittest.mock import patch

import pandas as pd
import pytest

from oellm.main import schedule_evals

MODEL_A = "/scratch/checkpoints/iter_0002000"
MODEL_B = "/scratch/checkpoints/iter_0004000"


def _row(*fields: object) -> str:
    """A jobs.tsv row: the job reads the tab-separated manifest, not jobs.csv."""
    return "\t".join(str(f) for f in fields)


SAMPLE_ROWS = [
    _row(MODEL_A, "sib200_eus_Latn", 0, "lm-eval-harness"),
    _row(MODEL_A, "include_base_44_basque", 0, "lm-eval-harness"),
    _row(MODEL_A, "xnli_spa_Latn", 0, "lm-eval-harness"),
    _row(MODEL_A, "belebele_eus_Latn_cf", 0, "lighteval"),
    _row(MODEL_A, "mmlu", 5, "lm-eval-harness"),
    _row(MODEL_B, "sib200_eus_Latn", 0, "lm-eval-harness"),
]

TEMPLATE_FIELDS = {
    "csv_path": "/tmp/jobs.csv",
    "max_array_len": 128,
    "array_limit": 0,
    "num_jobs": 1,
    "total_evals": len(SAMPLE_ROWS),
    "log_dir": "/tmp/logs",
    "evals_dir": "/tmp/results",
    "time_limit": "03:59:00",
    "slurm_mem": "96G",
    "limit": "",
    "log_samples": "",
    "venv_path": "",
    "lm_eval_include_path": "/tmp/tasks",
    "lighteval_custom_tasks": "/tmp/custom_tasks.py",
    "hf_hub_offline": 1,
    "additional_model_args": "batch_size=32",
    "evalchemy_dir": "/opt/evalchemy",
    "tasks_per_job": 8,
    "judgearena_args": "",
    "judgearena_data": "/tmp/judgearena-data",
    "samples_dir": "/tmp",
}

requires_awk = pytest.mark.skipif(
    shutil.which("awk") is None or shutil.which("bash") is None,
    reason="awk or bash not available",
)


def _render(**overrides: object) -> str:
    template = (files("oellm.resources") / "template.sbatch").read_text()
    return template.format(**{**TEMPLATE_FIELDS, **overrides}).replace("\r\n", "\n")


def _awk_program() -> str:
    """The batching program, taken from the rendered script rather than duplicated."""
    match = re.search(r"^BATCH_ROWS_AWK='\n(.*?)^'$", _render(), re.S | re.M)
    assert match, "batching awk block not found in the rendered template"
    return match.group(1)


# The job's names for the fields of a batch line, under the keys the tests use.
_FIELD_KEYS = {
    "model_path": "model",
    "task_path": "tasks",
    "n_shot": "n_shot",
    "eval_suite": "suite",
    "decontaminated": "decontaminated",
    "apply_chat_template": "chat",
}


def _batches(rows: list[str], tasks_per_job: int = 8) -> list[dict[str, str]]:
    """Run the template's batching step over jobs.tsv rows, and read its output
    with the template's own `while read` line, as the job would: bash's `read`
    joins adjacent tabs, so an empty field must not shift the ones after it."""
    result = subprocess.run(
        [
            "awk",
            "-F\t",
            "-v",
            f"max_tasks={tasks_per_job}",
            "-v",
            "OFS=\t",
            _awk_program(),
        ],
        input="\n".join(rows) + "\n",
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    (loop,) = re.findall(r"^while IFS=\$'\\t' read -r .*$", _render(), re.M)
    names = loop.split("read -r ", 1)[1].split()
    show = "printf '%s\\037' " + " ".join(f'"${name}"' for name in names) + "; echo"
    read = subprocess.run(
        ["bash", "-c", f"{loop}\ndo\n{show}\ndone"],
        input=result.stdout,
        capture_output=True,
        text=True,
        check=True,
    )
    return [
        {
            _FIELD_KEYS[name]: value
            for name, value in zip(names, line.split("\x1f")[:-1], strict=True)
        }
        for line in read.stdout.splitlines()
    ]


@requires_awk
def test_tasks_sharing_a_model_become_one_invocation() -> None:
    batches = _batches(SAMPLE_ROWS)

    lm_eval_zero_shot = [
        b
        for b in batches
        if b["model"] == MODEL_A
        and b["suite"] == "lm-eval-harness"
        and b["n_shot"] == "0"
    ]
    assert len(lm_eval_zero_shot) == 1
    assert (
        lm_eval_zero_shot[0]["tasks"]
        == "sib200_eus_Latn,include_base_44_basque,xnli_spa_Latn"
    )


@requires_awk
def test_no_evaluation_is_lost_or_duplicated() -> None:
    batches = _batches(SAMPLE_ROWS)

    scheduled = [
        (b["model"], task, b["n_shot"]) for b in batches for task in b["tasks"].split(",")
    ]
    expected = [tuple(row.split("\t")[:3]) for row in SAMPLE_ROWS]

    assert sorted(scheduled) == sorted(expected)


@requires_awk
def test_shot_count_suite_and_model_are_batch_boundaries() -> None:
    """--num_fewshot and the suite are per-invocation, so they cannot be merged."""
    batches = _batches(SAMPLE_ROWS)

    by_key = {(b["model"], b["n_shot"], b["suite"]): b["tasks"] for b in batches}
    assert by_key[(MODEL_A, "5", "lm-eval-harness")] == "mmlu"
    assert by_key[(MODEL_A, "0", "lighteval")] == "belebele_eus_Latn_cf"
    assert by_key[(MODEL_B, "0", "lm-eval-harness")] == "sib200_eus_Latn"


@requires_awk
def test_cap_bounds_the_batch_size() -> None:
    for tasks_per_job in (1, 2, 3):
        batches = _batches(SAMPLE_ROWS, tasks_per_job=tasks_per_job)
        assert all(len(b["tasks"].split(",")) <= tasks_per_job for b in batches)


@requires_awk
def test_cap_of_one_keeps_an_invocation_per_task() -> None:
    """The escape hatch: --tasks_per_job 1 is the pre-batching behaviour."""
    batches = _batches(SAMPLE_ROWS, tasks_per_job=1)

    assert len(batches) == len(SAMPLE_ROWS)


@requires_awk
def test_chat_template_is_a_batch_boundary() -> None:
    """--apply_chat_template is per-invocation, so chat and plain tasks never share a call."""
    rows = [
        _row(MODEL_A, "sib200_eus_Latn", 0, "lm-eval-harness", "", False),
        _row(MODEL_A, "cultural_robustness", 0, "lm-eval-harness", "", True),
        _row(MODEL_A, "xnli_spa_Latn", 0, "lm-eval-harness", "", False),
    ]
    batches = _batches(rows)

    assert [(b["tasks"], b["chat"]) for b in batches] == [
        ("sib200_eus_Latn", "0"),
        ("cultural_robustness", "1"),
        ("xnli_spa_Latn", "0"),
    ]


def test_scheduled_csv_keeps_a_batch_adjacent(tmp_path: Path) -> None:
    """The collapse only fires on adjacent rows, so ordering has to preserve groups."""
    with (
        patch("oellm.main._load_cluster_env"),
        patch("oellm.main._num_jobs_in_queue", return_value=0),
        patch.dict(os.environ, {"EVAL_OUTPUT_DIR": str(tmp_path)}),
    ):
        schedule_evals(
            models="EleutherAI/pythia-70m,EleutherAI/pythia-160m",
            task_groups="sib200-eu",
            n_shot=0,
            skip_checks=True,
            venv_path=str(Path(sys.prefix)),
            dry_run=True,
        )

    jobs_csv = next(iter(tmp_path.glob("**/jobs.csv")))
    df = pd.read_csv(jobs_csv)
    assert df["model_path"].nunique() > 1

    keys = list(zip(df["model_path"], df["n_shot"], df["eval_suite"], strict=True))
    runs = [key for index, key in enumerate(keys) if index == 0 or key != keys[index - 1]]
    assert len(runs) == len(set(runs)), "rows sharing a batch key are not adjacent"


@requires_awk
def test_decontaminated_rows_get_calls_of_their_own() -> None:
    """A decontaminated row runs with --samples, which applies to the whole
    lm_eval call, so it cannot share one with rows on whole tasks."""
    rows = [
        _row(MODEL_A, "mmlu", 5, "lm-eval-harness", ""),
        _row(MODEL_A, "mmlu", 5, "lm-eval-harness", "agenttrove-0.0"),
        _row(MODEL_A, "mmlu_prox_de", 5, "lm-eval-harness", "agenttrove-0.0"),
        _row(MODEL_A, "global_mmlu_full_de", 5, "lm-eval-harness"),
    ]
    assert [(b["tasks"], b["decontaminated"]) for b in _batches(rows)] == [
        ("mmlu", ""),
        ("mmlu,mmlu_prox_de", "agenttrove-0.0"),
        ("global_mmlu_full_de", ""),
    ]


def test_a_decontaminated_row_runs_lm_eval_with_its_samples() -> None:
    script = _render(samples_dir="/evals/run")
    assert '--samples "/evals/run/samples-$decontaminated.json"' in script
    assert (
        'RUN_NAME="$RUN_ID${decontaminated:+--decontaminated--$decontaminated}"' in script
    )
    assert '--output_path "$EVAL_OUT_DIR/$RUN_NAME.json"' in script
    # For the few-shot examples of oellm's MMMLU high_school_mathematics tasks.
    assert (
        'export OELLM_DECONTAMINATED_SAMPLES="/evals/run/samples-$decontaminated.json"'
        in script
    )
    assert "unset OELLM_DECONTAMINATED_SAMPLES" in script


def _lm_eval_setup(rows: list[str], scheduling_env: dict[str, str]) -> list[list[str]]:
    """CACHE_ARGS and the samples path, plain and for the container, as the job
    sets them for *rows* (their decontaminated value) run one after the other in
    one shell: the template rendered as schedule renders it, with the scheduling
    shell's environment substituted, and run with CACHE_REQUESTS."""
    script = Template(_render(samples_dir="/evals/run")).safe_substitute(scheduling_env)
    match = re.search(
        r"^ *CACHE_ARGS=.*?^ *unset OELLM_DECONTAMINATED_SAMPLES .*?\n *fi$",
        script,
        re.S | re.M,
    )
    assert match, "lm-eval setup block not found in the rendered template"
    show = (
        'echo "=$CACHE_ARGS|$OELLM_DECONTAMINATED_SAMPLES'
        '|$SINGULARITYENV_OELLM_DECONTAMINATED_SAMPLES"'
    )
    result = subprocess.run(
        ["bash", "-c", "".join(f'decontaminated="{d}"\n{match.group(0)}\n{show}\n' for d in rows)],
        env={"PATH": os.environ["PATH"], "CACHE_REQUESTS": "true"},
        capture_output=True,
        text=True,
        check=True,
    )  # fmt: skip
    return [line[1:].split("|") for line in result.stdout.splitlines() if line[:1] == "="]


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash not available")
def test_a_decontaminated_row_never_caches_requests() -> None:
    """lm-eval's request cache ignores --samples, so a decontaminated run would
    score the requests a full run cached for all documents."""
    assert _lm_eval_setup([""], {})[0][0] == "--cache_requests true"
    assert _lm_eval_setup(["agenttrove-0.0"], {})[0][0] == ""
    # The lm_eval call takes the flag from CACHE_ARGS alone.
    script = Template(_render()).safe_substitute({})
    (call,) = re.findall(r"run_python -m lm_eval .*?EVAL_STATUS", script, re.S)
    assert "$CACHE_ARGS" in call
    assert "--cache_requests" not in call


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash not available")
def test_the_samples_path_is_the_row_s_not_the_scheduling_shell_s() -> None:
    stale = {"OELLM_DECONTAMINATED_SAMPLES": "/old/samples-agenttrove-0.0.json"}
    path = "/evals/run/samples-agenttrove-0.0.json"
    assert _lm_eval_setup(["agenttrove-0.0"], stale)[0][1:] == [path, path]


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash not available")
def test_a_full_row_after_a_decontaminated_one_in_the_same_job_runs_as_alone() -> None:
    """Otherwise oellm's MMMLU tasks would take the decontaminated run's
    few-shot examples in a full run."""
    _, full = _lm_eval_setup(["agenttrove-0.0", ""], {})
    assert full == ["--cache_requests true", "", ""]


@requires_awk
def test_model_args_survive_the_manifest() -> None:
    """A model with args holds a comma (a/b,revision=x); the tab-separated
    manifest keeps it in one field, so batching gives it back whole (#132)."""
    rows = [
        _row("a/b,revision=x", "sib200_eus_Latn", 0, "lm-eval-harness", ""),
        _row("a/b,revision=x", "xnli_spa_Latn", 0, "lm-eval-harness", ""),
        _row("a/b,revision=x", "mmlu", 5, "lm-eval-harness", "agenttrove-0.0"),
        _row("c/d", "sib200_eus_Latn", 0, "lm-eval-harness", ""),
    ]
    batches = _batches(rows)
    assert [
        (b["model"], b["tasks"], b["n_shot"], b["decontaminated"]) for b in batches
    ] == [
        ("a/b,revision=x", "sib200_eus_Latn,xnli_spa_Latn", "0", ""),
        ("a/b,revision=x", "mmlu", "5", "agenttrove-0.0"),
        ("c/d", "sib200_eus_Latn", "0", ""),
    ]


@requires_awk
def test_scheduled_model_args_reach_the_job(tmp_path: Path) -> None:
    """--models keeps revision=... with its model (#132), jobs.csv and the
    jobs.tsv manifest both record it, and the job's batching step reads it back."""
    with (
        patch("oellm.main._load_cluster_env"),
        patch("oellm.main._num_jobs_in_queue", return_value=0),
        patch.dict(os.environ, {"EVAL_OUTPUT_DIR": str(tmp_path)}),
    ):
        schedule_evals(
            models="EleutherAI/pythia-70m,revision=step3000,EleutherAI/pythia-160m",
            task_groups="sib200-eu[eus_Latn|spa_Latn]",
            skip_checks=True,
            venv_path=str(Path(sys.prefix)),
            dry_run=True,
        )

    expected = {"EleutherAI/pythia-70m,revision=step3000", "EleutherAI/pythia-160m"}
    jobs_csv = next(iter(tmp_path.glob("**/jobs.csv")))
    assert set(pd.read_csv(jobs_csv)["model_path"]) == expected
    jobs_tsv = jobs_csv.with_suffix(".tsv")
    assert set(pd.read_csv(jobs_tsv, sep="\t")["model_path"]) == expected
    batches = _batches(jobs_tsv.read_text().splitlines()[1:])
    assert {b["model"] for b in batches} == expected
