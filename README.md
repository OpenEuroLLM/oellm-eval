# OpenEuroLLM Eval (oellm-eval)

A lightweight CLI for scheduling LLM evaluations across multiple HPC clusters using SLURM job arrays and Singularity containers.

## Features

- **Schedule evaluations** on multiple models and tasks: `oellm-eval schedule`
- **Collect results** and check for missing evaluations: `oellm-eval collect`
- **Task groups** for pre-defined evaluation suites with automatic dataset pre-downloading
- **Multi-cluster support** with auto-detection (Leonardo, LUMI, JURECA, Snellius)
- **Automatic building and deployment of containers**

## Quick Start

**Prerequisites:**
- Install [uv](https://docs.astral.sh/uv/#installation)
- Set the `HF_HOME` environment variable to point to your HuggingFace cache directory (e.g. `export HF_HOME="/path/to/your/hf_home"`, on LUMI use the shared project cache `/scratch/project_465002530/cache`). This is where models and datasets will be cached. Compute nodes typically have no internet access, so all assets must be pre-downloaded into this directory.

```bash
# Install the package
uv tool install -p 3.12 git+https://github.com/OpenEuroLLM/oellm-eval.git@stable

# Run evaluations using a task group (recommended)
oellm-eval schedule \
    --models "microsoft/DialoGPT-medium,EleutherAI/pythia-160m" \
    --task_groups "open-sci-0.01"

# Or specify individual tasks
oellm-eval schedule \
    --models "EleutherAI/pythia-160m" \
    --tasks "hellaswag,mmlu" \
    --n_shot 5
```

Model args such as a revision stay attached to the model before them, so
`--models "openeurollm/prelude,revision=iter_0953312,EleutherAI/pythia-160m"` is two models.

This will automatically:
- Detect your current HPC cluster (Leonardo, LUMI, JURECA, or Snellius)
- Download and cache the specified models
- Pre-download datasets for known tasks (see warning below)
- Generate and submit a SLURM job array with appropriate cluster-specific resources and using containers built for this cluster

In case you do not want to rely on the containers provided on a given cluster or try out specific package versions, you can use a custom environment by passing `--venv_path`, see [docs/VENV.md](docs/VENV.md).

## Task Groups

Task groups are pre-defined evaluation suites in [`task-groups.yaml`](oellm/resources/task-groups.yaml). Each group specifies tasks, their n-shot settings, and HuggingFace dataset mappings.

Available task groups:
- `crows-pairs` - CrowS-Pairs social bias benchmark (English, 0-shot, `pct_stereotype`)
- `bpb-corpus` - Bits-per-byte on held-out text (WikiText-2, 0-shot, `bits_per_byte`).  For BPB on your own text, see [docs/TASKS.md](docs/TASKS.md#bits-per-byte-on-your-own-text)
- `bpb-flores-eu` - Bits-per-byte on FLORES-200 devtest in the 36 OpenEuroLLM target languages (0-shot, `bits_per_byte`, lower is better). Each source article's sentences are scored as one document. `facebook/flores` is gated, so the HF token must have access
- `bpb-mc-en` - Gold-answer bits-per-byte on English multiple-choice tasks (ARC-Easy/Challenge, HellaSwag, OpenBookQA, PIQA, Social IQa, Winogrande; 5-shot, `bits_per_byte`, lower is better).
- `open-sci-0.01` - Standard benchmarks (COPA, MMLU, HellaSwag, ARC, etc.)
- `belebele-eu-5-shot` - Belebele European language tasks
- `flores-200-eu-to-eng` / `flores-200-eng-to-eu` - Translation tasks
- `global-mmlu-eu` - Global MMLU in EU languages
- `mgsm-eu` - Multilingual GSM benchmarks
- `polymath-eu-low` / `polymath-eu-medium` / `polymath-eu-high` / `polymath-eu-top` - PolyMath multilingual math reasoning (EU languages, 0-shot, `\boxed{}` answer extraction), one group per difficulty tier
- `generic-multilingual` - XWinograd, XCOPA, XStoryCloze
- `include` - INCLUDE benchmarks
- `gpqa-diamond` - GPQA Diamond, generative (0-shot, pass@1, up to 32768 new tokens) for instruct/reasoning checkpoints, in English and Finnish (professionally post-edited `LumiOpen/GPQA-FI`). English reads the gated `Idavidrein/gpqa`, so the HF token must have access. Defined as custom lighteval tasks, see [docs/TASKS.md](docs/TASKS.md#custom-lighteval-tasks). Schedule it separately with a small `BATCH_SIZE`, see [Lighteval Batch Size](#lighteval-batch-size)
- `aime2025` / `aime2026` - AIME 2025 / 2026, generative (0-shot, greedy pass@1, up to 32768 new tokens) for reasoning checkpoints. English uses the original problems; AIME 2025 also runs in Czech, Danish, German, Finnish, Slovak and Swedish, AIME 2026 in Danish and Finnish (professionally translated `LumiOpen/mAIME2025` / `LumiOpen/mAIME2026`). Custom lighteval tasks, scheduled like `gpqa-diamond`; see [Long generations](#long-generations-gpqa-diamond-aime2025-aime2026)
- `toxigen` - ToxiGen hate speech detection benchmark (English, 0-shot, accuracy); see [benchmark details](docs/TASKS.md#toxigen)

Super groups combine multiple task groups:
- `oellm-multilingual` - All multilingual benchmarks combined
- `multilingual-oellm-eu` - Every multilingual benchmark, in the 36 prioritised
  OpenEuroLLM target languages (24 official EU languages,
  Catalan/Basque/Galician, candidate members, Icelandic/Norwegian). 401 eval
  units across all 15 multilingual benchmarks and both eval suites:

  ```bash
  oellm-eval schedule --models "my-model" --task_groups "multilingual-oellm-eu"
  ```

  Russian, Hebrew, Armenian, Azerbaijani and Belarusian were dropped from
  `global-mmlu-eu` and `include` to make this possible, so they are no longer
  reachable through any task group.

```bash
# Use a task group
oellm-eval schedule --models "model-name" --task_groups "open-sci-0.01"

# Use multiple task groups
oellm-eval schedule --models "model-name" --task_groups "belebele-eu-5-shot,global-mmlu-eu"

# Use a super group
oellm-eval schedule --models "model-name" --task_groups "oellm-multilingual"
```

### Filtering by language

Scope a task group (or super group) to one or more languages by attaching a
`[...]` bracket to its name. Languages use canonical
[`lang_Script`](https://en.wikipedia.org/wiki/IETF_language_tag) codes (e.g.
`deu_Latn`, `fra_Latn`); codes inside a bracket may be separated by `,` or `|`.

```bash
# The applicable subset of the multilingual super group for one language —
# the simplest way to evaluate a monolingual model on its language across
# every multilingual benchmark (FLORES, Belebele, Global-MMLU, INCLUDE, MGSM,
# …), spanning both lm-eval-harness and lighteval.
oellm-eval schedule --models "my-model" --task_groups "oellm-multilingual[deu_Latn]"

# Every benchmark in the registry for one language. `all` is an auto-generated
# super group (always spans every task group, no hand-maintenance) — use it for
# the complete per-language set rather than the curated `oellm-multilingual`.
oellm-eval schedule --models "my-model" --task_groups "all[deu_Latn]"

# A single benchmark, scoped to German.
oellm-eval schedule --models "my-model" --task_groups "sib200-eu[deu_Latn]"

# Multiple languages inside one bracket.
oellm-eval schedule --models "my-model" --task_groups "sib200-eu[fra_Latn|deu_Latn]"

# Different languages per benchmark in one run — French SIB-200 *and* German FLORES.
oellm-eval schedule --models "my-model" \
    --task_groups "sib200-eu[fra_Latn],flores-200-eu-to-eng[deu_Latn]"

# No bracket: the group is unchanged — all of its languages.
oellm-eval schedule --models "my-model" --task_groups "sib200-eu"
```

Each task's language is derived in code from the `{lang}` value of a
`valid_langs` template, or the task's `subset` for explicitly-listed
multilingual groups (see [docs/TASKS.md](docs/TASKS.md)). No per-task tagging is
needed — adding a benchmark with a `valid_langs` template makes its languages
filterable automatically.

Notes:

- Use the precise canonical `lang_Scri` code (e.g. `deu_Latn`). Looser
  spellings such as `de` or `german` are rejected; if you pass one, the error
  names the canonical code to use instead.
- An **unknown** code (typo) errors and lists the valid codes.
- A bracket that matches **no task** in its group (e.g.
  `flores-200-eu-to-eng[ukr_Cyrl]`, since FLORES-EU has no Ukrainian) errors
  rather than silently scheduling nothing.
- When a bracket lists several languages and only **some** are present in the
  group, it keeps the matches and warns about the rest. Some languages simply
  lack certain benchmarks (e.g. Italian/Portuguese have no MGSM), so a super
  group bracket transparently omits the missing ones.

## Running Locally (without SLURM)

The `--local` flag lets you run evaluations directly on your machine without a cluster or Singularity container. It generates the same eval script and executes it with bash, injecting fake SLURM environment variables so all tasks run sequentially in a single process. This is useful for testing that tasks and models are correctly configured before submitting to a cluster.

```bash
# 1. Add eval dependencies to the project venv
uv pip install lm-eval torch transformers accelerate "datasets<4.0.0"

# 2. Run evaluations locally — useful for smoke-testing with a small sample
oellm-eval schedule \
    --models "EleutherAI/pythia-160m" \
    --tasks "gsm8k" \
    --n_shot 0 \
    --venv_path .venv \
    --local true \
    --limit 1
```

Results are written to `./oellm-output/<timestamp>/results/`.

lm-eval-harness runs always pass `--write_out`, so the job log includes the prompt and gold target for the first sample of each task. To also save every sample, pass `--log_samples`. That writes `samples_*.jsonl` for lm-eval-harness and passes `--save-details` to lighteval. It is off by default because those files are large. evalchemy does not get the flag, because its benchmarks crash on it. Most of them (not HumanEval or LiveCodeBench) keep every question and model output in their results file anyway.

**Air-gapped cluster nodes (no internet):** batch jobs set `HF_HUB_OFFLINE=1` and get `HF_HOME` from your cluster env. With `--local`, the CLI defaults `HF_HOME` to `~/.cache/huggingface` if unset and would otherwise allow Hub access—so on a compute node without network, export your real cache and offline flag before running, for example:

```bash
export HF_HOME=/leonardo_work/OELLM_prod2026/users/shaldar0/oellm-evals/hf_data
export HF_HUB_OFFLINE=1
oellm-eval schedule ... --venv_path .venv --local true
```

The `HF_HUB_OFFLINE` value is read when you invoke `oellm-eval` and baked into the generated script.

## SLURM Overrides

Override cluster defaults (partition, account, time limit, memory, etc.) with `--slurm_template_var` (JSON object). Provide `SLURM_MEM` to request an exact host memory amount, otherwise falls back to a default of `96G`.

```bash
# Use a different partition (e.g. dev-g on LUMI when small-g is crowded)
oellm-eval schedule --models "model-name" --task_groups "open-sci-0.01" \
  --slurm_template_var '{"PARTITION":"dev-g"}'

# Multiple overrides: partition, account, time limit, GPUs, exact RAM
oellm-eval schedule --models "model-name" --task_groups "open-sci-0.01" \
  --slurm_template_var '{"PARTITION":"dev-g","ACCOUNT":"myproject","TIME":"02:00:00","GPUS_PER_NODE":2,"SLURM_MEM":"96G"}'
```

Use exact env var names: `PARTITION`, `ACCOUNT`, `GPUS_PER_NODE`, `SLURM_MEM`. `TIME` (HH:MM:SS) overrides the time limit.

## LLM Judge benchmarks (JudgeArena)

LLM judge benchmarks are available through JudgeArena. Packaged tasks are
registered in `task-groups.yaml`, so they use the JudgeArena runner
automatically:

```bash
oellm-eval schedule \
  --models /path/to/model \
  --tasks arena-hard-v2.0 \
  --n_shot 0 \
  --judgearena_kwargs '{"judge.model":"OpenRouter/google/gemma-4-31b-it"}'
```

Use `--task_groups elo-en`, `elo-eu`, or `elo-multilingual` to schedule the
language-specific ELO tasks. The standalone `-ja` task variants are not
registered.

Pass JudgeArena runtime settings such as the judge model through
`--judgearena_kwargs`. Use `--limit` to set the number of instructions. Local
task files, prompt overrides, and `meta-eval-*` tasks are not supported.

The selected venv or container must include the `judgearena` command. Use
`--download_only true` to download each selected task into the shared
`JUDGEARENA_DATA` and `HF_HOME` directories before an offline cluster run:

```bash
oellm-eval schedule \
  --models /path/to/model \
  --task_groups judgearena \
  --download_only true
```

`oellm-eval collect` reads `run-metadata.v1.json` and adds its numeric metrics to
the result CSV. It leaves JudgeArena's reports and annotations unchanged.

## Lighteval Batch Size

For lighteval runs, generated jobs default to `batch_size=1` for local runs and
`batch_size=32` for non-local (SLURM/cluster) runs. This reduces the risk of
out-of-memory failures where lighteval's auto batch-size detection can be
overly optimistic for multiple-choice loglikelihood tasks. You can still
override these defaults:

```bash
# Set an explicit batch size (overrides the local/cluster default)
BATCH_SIZE=8 oellm-eval schedule \
  --models "model-name" \
  --task_groups "belebele-eu-cf" \
  --venv_path .venv
```

If you need full manual control over all model args, set `MODEL_ARGS`,
for example:

```bash
MODEL_ARGS='batch_size=8' oellm-eval schedule \
  --models "model-name" --task_groups "belebele-eu-cf" --venv_path .venv
```

### Long generations (`gpqa-diamond`, `aime2025`, `aime2026`)

These tasks generate up to 32768 tokens per sample, and `lighteval accelerate`
keeps a float32 score vector the size of the vocabulary for every generated
token of every sequence in the batch. At 32k tokens that is ~20 GB per
sequence for a 150k-token vocabulary (Qwen, Llama 3), plus ~5 GB of KV cache
for a 7-8B model, on top of the weights. Reasoning models write that much: with
Qwen3-8B, `batch_size=8` ran out of memory on a 256 GB MI325X, so the default
`batch_size=32` does not fit either. Schedule the group on its own with a batch
size that fits, for example:

```bash
# 64 GB GPU (one LUMI MI250X GCD): Qwen2.5-7B-Instruct completed both languages
BATCH_SIZE=1 oellm-eval schedule --models "model-name" --task_groups "gpqa-diamond"
# 256 GB GPU (MI325X): Qwen3-8B completed 40 Finnish questions
BATCH_SIZE=4 oellm-eval schedule --models "model-name" --task_groups "gpqa-diamond"
```

Expect hours per language: a batch runs until its longest sample stops, so one
long answer holds up the whole batch. With `BATCH_SIZE=1` on one MI250X GCD,
Qwen2.5-7B-Instruct took 1.5 h for English and 2.8 h for Finnish.

AIME is 30 problems per language, so one greedy pass is a noisy estimate, and
reasoning-model results are usually averaged over many samples (avg@64). That
doesn't work through `lighteval accelerate`: it generates a problem's samples
together, and with Qwen3-8B on AIME 2025 on one 256 GB MI325X even two samples
per problem ran out of memory (one took about 10 minutes per problem and peaked
at 33 GB allocated; at n=2, 4 and 8 PyTorch held all 256 GB with 41 to 156 GB in
use, also with `PYTORCH_HIP_ALLOC_CONF=expandable_segments:True`). Its
transformers backend also doesn't turn sampling on for a temperature, so it
fails for checkpoints whose generation config doesn't. For avg@n, use a vLLM
backend such as the [LumiOpen lighteval fork](https://github.com/LumiOpen/lighteval)'s
`maime25_avg`/`maime26_avg` tasks, which these tasks follow.

### Workaround for `acc_norm` tasks

> [!WARNING]
> There is currently an upstream `lighteval` issue affecting tasks that use the
> `acc_norm` metric. `LogProbTokenNorm` may raise an `IndexError` when
> `choices_tokens` is shorter than `choices_logprob`.
>
> Until the upstream fix is available, manually apply the change proposed in
> [huggingface/lighteval#1171](https://github.com/huggingface/lighteval/pull/1171)
> to `src/lighteval/metrics/normalizations.py` in your local `lighteval`
> installation.
>
> When using the patched local installation, pass `--venv_path .venv` (or the
> path to your patched virtual environment) so that the modified `lighteval`
> installation is used.
>
> See [huggingface/lighteval#1170](https://github.com/huggingface/lighteval/issues/1170)
> for details about the bug and [OpenEuroLLM/oellm-eval#60](https://github.com/OpenEuroLLM/oellm-eval/pull/60)
> for the previously documented workaround.

## ⚠️ Dataset Pre-Download Warning

**Datasets are only automatically pre-downloaded for tasks defined in [`task-groups.yaml`](oellm/resources/task-groups.yaml).**

If you use custom tasks via `--tasks` that are not in the task groups registry, the CLI will attempt to look them up but **cannot guarantee the datasets will be cached**. This may cause failures on compute nodes that don't have network access.

**Recommendation:** Use `--task_groups` when possible, or ensure your custom task datasets are already cached in `$HF_HOME` before scheduling.

## Collecting Results

After evaluations complete, collect results into a CSV.  `collect-results` **recursively** searches the given directory for every `jobs.csv` file and every `.json` result file, so you can point it at a top-level output folder that contains many sub-runs:

```
output/
├── hellaswag_mt1/
│   ├── jobs.csv
│   └── results/
├── hellaswag_mt2/
│   ├── jobs.csv
│   └── results/
└── global_mmlu1/
    ├── jobs.csv
    └── results/
```

```bash
# Basic collection
oellm-eval collect --results_dir /path/to/eval-output-dir

# Check for missing evaluations and create a CSV for re-running them
oellm-eval collect --results_dir /path/to/eval-output-dir --check true --output_csv results.csv
```

All `jobs.csv` files found under `results_dir` are merged into one; if the same `(model_path, task_path, n_shot)` row appears in multiple files the later-sorted entry wins (override duplicates). The merged jobs list is then compared against all `.json` result files found recursively.

The `--check` flag outputs a `results_missing.csv` that can be used to re-schedule failed jobs:

```bash
oellm-eval schedule --eval_csv_path results_missing.csv
```

### Scores without contaminated samples

To report scores without blocklisted test rows, schedule the runs with `--log_samples`, then run:

```bash
oellm-eval collect --results_dir /path/to/eval-output-dir \
    --exclude_samples /path/to/blocklist
```

The blocklist is a directory with one `<benchmark>.jsonl` per benchmark, holding the original dataset rows. [`sample-exclusion.yaml`](oellm/resources/sample-exclusion.yaml) lists the tasks each benchmark appears in.

Each affected task gets extra rows with `subset=clean`, recomputed without the blocklisted rows, and an `n_excluded` column. A contaminated sample is removed from every language, and from copies of the benchmark in other suites (for example GSM8K questions in MGSM and PolyMath).

Some scores can't be recomputed exactly, so `collect` leaves them out with a warning: bootstrapped standard errors, and lighteval's chrF, chrF++ and TER. It stops with an error if a metric can't be recomputed at all (such as SQuAD v2's F1), or if the saved samples don't reproduce the reported score. Runs made with `--limit`, or without saved samples, get no clean rows.

JudgeArena's win-rate tasks (AlpacaEval, arena-hard, m-ArenaHard) need no `--log_samples`: every run saves each battle's question and the judge's preference. `collect` recomputes their win rates without the blocklisted questions, in every language and in both answer orders, and leaves out with a warning AlpacaEval's length-controlled win rate and arena-hard's bootstrapped intervals. The ELO tasks fit ratings over all battles at once, so they get no clean rows.

### Evaluating without contaminated samples

```bash
oellm-eval schedule --models "my-model" \
    --task_groups decontaminated-agenttrove-0.0
```

This group runs the lm-eval tasks on all their test questions except the ones the decontamination pipeline flagged in agenttrove-0.0. The list of questions is in [`oellm/resources/decontaminated/agenttrove-0.0.json`](oellm/resources/decontaminated/agenttrove-0.0.json), so the pipeline output isn't needed. `collect` reports these results with `subset=decontaminated:agenttrove-0.0`. The `all` group doesn't include it.

Its scores match `collect --exclude_samples` for 0-shot tasks and for tasks whose few-shot examples are the first documents. Tasks that draw examples at random (GSM8K, BoolQ, MGSM) differ slightly.

Tasks in no other group run with the shots model reports commonly use, unless the examples would come from the test questions. GSM8K-Platinum has only test questions, so it runs as `gsm8k_platinum_cot`, with 8 fixed examples, and MMLU-Redux runs 0-shot.

One flagged question is among the first five few-shot examples of MMMLU's `high_school_mathematics`. This group uses the next question instead ([`mmmlu_decontaminated/`](oellm/resources/custom_lm_eval_tasks/mmmlu_decontaminated)), so the clean score from `collect --exclude_samples` still shows the flagged question as an example, and `collect` logs that.

## CSV-Based Scheduling

For full control, provide a CSV file with columns: `model_path`, `task_path`, `n_shot`, and optionally `eval_suite`:

```bash
oellm-eval schedule --eval_csv_path custom_evals.csv
```

## Installation

### General Installation

```bash
uv tool install -p 3.12 git+https://github.com/OpenEuroLLM/oellm-eval.git@stable
```

Update to latest:
```bash
uv tool upgrade oellm-eval
```

### Versions

`main` is the beta channel. Its version ends in `bN` (for example `0.3.0b1`), and any
commit on it may change what a task group measures. From 0.3.0 on, releases are git tags
such as `v0.3.0`, and the `stable` branch points at the latest one. Pin a tag for an
evaluation campaign so that every run uses the same tasks, shots and metrics:

```bash
uv tool install -p 3.12 git+https://github.com/OpenEuroLLM/oellm-eval.git@v0.3.0   # pinned
uv tool install -p 3.12 git+https://github.com/OpenEuroLLM/oellm-eval.git@stable   # latest release
uv tool install -p 3.12 git+https://github.com/OpenEuroLLM/oellm-eval.git          # main (beta)
```

`uv tool upgrade oellm-eval` keeps you on the ref you installed from. Include the output
of `oellm-eval --version` in bug reports. [CHANGELOG.md](CHANGELOG.md) lists what changed in
each version, with the changes that can affect results in a section of their own. How
versions are chosen and releases are cut is described in [docs/RELEASING.md](docs/RELEASING.md).

### JURECA/JSC Specifics

Due to limited space in `$HOME` on JSC clusters, set these environment variables:

```bash
export UV_CACHE_DIR="/p/project1/<project>/$USER/.cache/uv-cache"
export UV_INSTALL_DIR="/p/project1/<project>/$USER/.local"
export UV_PYTHON_INSTALL_DIR="/p/project1/<project>/$USER/.local/share/uv/python"
export UV_TOOL_DIR="/p/project1/<project>/$USER/.cache/uv-tool-cache"
```

### UFAL Specifics

Due to limited space in `$HOME` on UFAL cluster, set these environment variables for your personal copies of tools and models:

```bash
basedir="/lnet/troja/tmp/$USER"
export UV_CACHE_DIR="$basedir/cache/uv-cache"
export UV_INSTALL_DIR="$basedir/local"
export UV_PYTHON_INSTALL_DIR="$basedir/local/share/uv/python"
export UV_TOOL_DIR="$basedir/cache/uv-tool-cache"
export HF_HOME="$basedir/cache/huggingface"
```

Then, please install the virtual environment that is compatible with UFAL cluster as follows:
```bash
uv venv --python 3.11
uv pip install -r requirements-venv-ufal.txt --no-deps
```

To run an evaluation, you **MUST** include the `--venv_path <installed_venv_path>`, as the UFAL cluster does not support containers (for now, Jun 23 2026), for example:
```bash
oellm-eval schedule \
    --models "EleutherAI/pythia-160m" \
    --tasks "gsm8k" \
    --n_shot 0 \
    --venv_path .venv
```

Later, we will add recommendation for a project-wide setting to share tools and models.


## Supported Clusters:
We support: Leonardo, Lumi, Jureca, Jupiter, and Snellius

## CLI Options

```bash
oellm-eval schedule --help
```

## Development

```bash
# Clone and install in dev mode
git clone https://github.com/OpenEuroLLM/oellm-eval.git
cd oellm-eval
uv sync --extra dev

# Run dataset validation tests
uv run pytest tests/test_datasets.py -v

# Download-only mode for testing
uv run oellm-eval schedule --models "EleutherAI/pythia-160m" --task_groups "open-sci-0.01" --download_only true
```

## Deploying containers

Containers are deployed manually since [PR #46](https://github.com/OpenEuroLLM/oellm-eval/pull/46) to save costs.

To build and deploy them, select run workflow in [Actions](https://github.com/OpenEuroLLM/oellm-eval/actions/workflows/build-and-push-apptainer.yml).


## Troubleshooting

**HuggingFace quota issues**: Ensure you're logged in with `HF_TOKEN` and are part of the [OpenEuroLLM](https://huggingface.co/OpenEuroLLM) organization.

**Dataset download failures on compute nodes**: Use `--task_groups` for automatic dataset caching, or pre-download datasets manually before scheduling.
