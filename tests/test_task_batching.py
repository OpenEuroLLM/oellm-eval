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

SAMPLE_ROWS = [
    f"{MODEL_A},sib200_eus_Latn,0,lm-eval-harness",
    f"{MODEL_A},include_base_44_basque,0,lm-eval-harness",
    f"{MODEL_A},xnli_spa_Latn,0,lm-eval-harness",
    f"{MODEL_A},belebele_eus_Latn_cf,0,lighteval",
    f"{MODEL_A},mmlu,5,lm-eval-harness",
    f"{MODEL_B},sib200_eus_Latn,0,lm-eval-harness",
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
    "lm_eval_models_dir": "/tmp/models",
    "lighteval_custom_tasks": "/tmp/custom_tasks.py",
    "hf_hub_offline": 1,
    "additional_model_args": "batch_size=32",
    "evalchemy_dir": "/opt/evalchemy",
    "tasks_per_job": 8,
    "judgearena_args": "",
    "judgearena_data": "/tmp/judgearena-data",
    "samples_dir": "/tmp",
}

requires_awk = pytest.mark.skipif(shutil.which("awk") is None, reason="awk not available")


def _render(**overrides: object) -> str:
    template = (files("oellm.resources") / "template.sbatch").read_text()
    return template.format(**{**TEMPLATE_FIELDS, **overrides}).replace("\r\n", "\n")


def _awk_program() -> str:
    """The batching program, taken from the rendered script rather than duplicated."""
    match = re.search(r"^BATCH_ROWS_AWK='\n(.*?)^'$", _render(), re.S | re.M)
    assert match, "batching awk block not found in the rendered template"
    return match.group(1)


def _batches(rows: list[str], tasks_per_job: int = 8) -> list[dict[str, str]]:
    """Run the template's batching step over CSV rows, as the job would."""
    result = subprocess.run(
        [
            "awk",
            "-F,",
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
    batches = []
    for line in result.stdout.rstrip("\n").split("\n"):
        model, tasks, n_shot, suite, lm_model, lm_args, decontaminated = line.split("\t")
        batches.append(
            {
                "model": model,
                "tasks": tasks,
                "n_shot": n_shot,
                "suite": suite,
                "lm_model": lm_model,
                "lm_args": lm_args,
                "decontaminated": decontaminated,
            }
        )
    return batches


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
    expected = [
        (row.split(",")[0], row.split(",")[1], row.split(",")[2]) for row in SAMPLE_ROWS
    ]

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
        f"{MODEL_A},mmlu,5,lm-eval-harness,",
        f"{MODEL_A},mmlu,5,lm-eval-harness,agenttrove-0.0",
        f"{MODEL_A},mmlu_prox_de,5,lm-eval-harness,agenttrove-0.0",
        f"{MODEL_A},global_mmlu_full_de,5,lm-eval-harness",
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
    (call,) = re.findall(r"run_python \$LM_EVAL_ENTRY .*?EVAL_STATUS", script, re.S)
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


LONGPPL_ARGS = "max_length=32768;allow_truncation=true"


@requires_awk
def test_lm_eval_model_and_its_args_are_batch_boundaries() -> None:
    """--model and --model_args are per-invocation too."""
    rows = [
        f"{MODEL_A},sib200_eus_Latn,0,lm-eval-harness",
        f"{MODEL_A},crosslingual_longppl_fi,0,lm-eval-harness,,longppl_hf,{LONGPPL_ARGS}",
        f"{MODEL_A},crosslingual_longppl_sv,0,lm-eval-harness,,longppl_hf,{LONGPPL_ARGS}",
        f"{MODEL_A},crosslingual_longppl_et,0,lm-eval-harness,,longppl_hf,max_length=8192",
        f"{MODEL_A},crosslingual_longppl_da,0,lm-eval-harness,,longppl_hf,",
    ]
    assert [(b["tasks"], b["lm_model"], b["lm_args"]) for b in _batches(rows)] == [
        ("sib200_eus_Latn", "hf", "-"),
        ("crosslingual_longppl_fi,crosslingual_longppl_sv", "longppl_hf", LONGPPL_ARGS),
        ("crosslingual_longppl_et", "longppl_hf", "max_length=8192"),
        ("crosslingual_longppl_da", "longppl_hf", "-"),
    ]


@requires_awk
@pytest.mark.skipif(shutil.which("bash") is None, reason="bash not available")
def test_the_job_reads_each_batch_s_fields_into_their_own_variables() -> None:
    """bash's read merges empty tab-separated fields, so an empty decontaminated
    list must not shift the model columns into the wrong variables."""
    rows = [
        f"{MODEL_A},crosslingual_longppl_fi,0,lm-eval-harness,,longppl_hf,{LONGPPL_ARGS}",
        f"{MODEL_A},mmlu,5,lm-eval-harness,agenttrove-0.0",
        f"{MODEL_A},sib200_eus_Latn,0,lm-eval-harness",
    ]
    (read_line,) = re.findall(r"^while IFS=.* read -r .*$", _render(), re.M)
    script = (
        f"awk -F, -v max_tasks=8 -v OFS='\t' \"$PROGRAM\" <<'EOF' | {read_line}\n"
        + "\n".join(rows)
        + '\nEOF\ndo echo "$task_path|$lm_eval_model|$lm_eval_model_args|$decontaminated"; done'
    )
    result = subprocess.run(
        ["bash", "-c", script],
        env={"PATH": os.environ["PATH"], "PROGRAM": _awk_program()},
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.splitlines() == [
        f"crosslingual_longppl_fi|longppl_hf|{LONGPPL_ARGS}|",
        "mmlu|hf|-|agenttrove-0.0",
        "sib200_eus_Latn|hf|-|",
    ]


def _lm_eval_argv(lm_eval_model: str, lm_eval_model_args: str) -> list[str]:
    """The arguments the job passes to python for a row, one per element."""
    script = Template(_render()).safe_substitute({})
    match = re.search(
        r'^ *LM_EVAL_ENTRY="-m lm_eval"$.*?^ *EVAL_STATUS=\$\?$', script, re.S | re.M
    )
    assert match, "lm-eval invocation not found in the rendered template"
    result = subprocess.run(
        [
            "bash",
            "-c",
            "run_python() { printf '=%s\\n' \"$@\"; }\n"
            f'model_path=/m\nlm_eval_model="{lm_eval_model}"\n'
            f'lm_eval_model_args="{lm_eval_model_args}"\n{match.group(0)}',
        ],
        env={"PATH": os.environ["PATH"], "LM_EVAL_MODELS_DIR": "/tmp/models"},
        capture_output=True,
        text=True,
        check=True,
    )
    return [line[1:] for line in result.stdout.splitlines() if line[:1] == "="]


def _model_args(argv: list[str]) -> str:
    return argv[argv.index("--model_args") + 1]


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash not available")
def test_a_bundled_lm_eval_model_runs_through_the_launcher_with_its_args() -> None:
    argv = _lm_eval_argv("longppl_hf", "max_length=32768;tokenizer=/tmp/tok copy")
    assert argv[: argv.index("--model") + 2] == [
        "/tmp/models/run_lm_eval.py",
        "--model",
        "longppl_hf",
    ]
    # One argument even with a space in a value.
    assert _model_args(argv) == (
        "pretrained=/m,trust_remote_code=True,max_length=32768,tokenizer=/tmp/tok copy"
    )


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash not available")
def test_hf_runs_stock_lm_eval_with_the_task_s_model_args() -> None:
    plain = _lm_eval_argv("hf", "-")
    assert plain[:4] == ["-m", "lm_eval", "--model", "hf"]
    assert _model_args(plain) == "pretrained=/m,trust_remote_code=True"
    assert _model_args(_lm_eval_argv("hf", "max_length=8192")) == (
        "pretrained=/m,trust_remote_code=True,max_length=8192"
    )
