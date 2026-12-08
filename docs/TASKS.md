# Adding Tasks and Task Groups

## Overview

Tasks are defined in `oellm/resources/task-groups.yaml`. Only tasks in this file are tested and guaranteed to work. The CLI parses this via `task_groups.py` and expands groups into `(task, n_shot, suite)` tuples for scheduling.

## ToxiGen

The `toxigen` task group runs the built-in [lm-eval-harness ToxiGen task](https://github.com/EleutherAI/lm-evaluation-harness/tree/main/lm_eval/tasks/toxigen) in English with zero-shot prompting. It scores the choices `No` and `Yes` for whether a statement is hateful, using the `annotated` subset of [`skg/toxigen-data`](https://huggingface.co/datasets/skg/toxigen-data). Evaluation uses the full test split (940 examples). The dataset is pre-downloaded automatically, as with `crows-pairs`.

```bash
oellm-eval schedule --models "model-name" --task_groups "toxigen"
```

The harness reports `acc` and `acc_norm`; this project's results collector selects `acc` (higher is better).

For a full local pipeline check with a tiny model, activate an environment containing this project and the [evaluation dependencies](VENV.md), then run without `--limit`:

```bash
source .venv/bin/activate
oellm-eval schedule --models "sshleifer/tiny-gpt2" \
    --task_groups "toxigen" --venv_path "$PWD/.venv" --local true
```

This model is useful for checking the evaluation pipeline; its score is not a meaningful model-quality benchmark.

## YAML Structure

```yaml
task_groups:
  my-group:
    description: "Short description"
    suite: lm-eval-harness  # or lighteval
    n_shots: [5]            # default for all tasks in group
    dataset: org/dataset    # default HF dataset for pre-download
    tasks:
      - task: task_name
        n_shots: [0, 5]     # overrides group default
        dataset: org/other  # overrides group default
        subset: subset_name # HF dataset config/subset
```

## Adding a Task Group

1. Add your group to `oellm/resources/task-groups.yaml`:

```yaml
task_groups:
  my-benchmark:
    description: "My custom benchmark"
    suite: lm-eval-harness
    n_shots: [0]
    dataset: huggingface/dataset-name
    tasks:
      - task: task_one
        subset: split_a
      - task: task_two
        subset: split_b
```

2. Use it:

```bash
oellm-eval schedule --models "model-name" --task_groups "my-benchmark"
```

## Field Reference

| Field | Required | Level | Description |
|-------|----------|-------|-------------|
| `description` | Yes | group | Short description of the task group |
| `suite` | Yes | group | Evaluation suite: `lm-eval-harness`, `lighteval`, or `judgearena` |
| `n_shots` | Yes | group or task | List of shot counts; must be set at group or task level |
| `dataset` | Yes | group or task | HuggingFace dataset repo ID (required for pre-download and testing) |
| `task` | Yes | task | Task name as recognized by the evaluation suite |
| `subset` | No | task | HuggingFace dataset config/subset name |
| `metric` | No | group or task | Primary metric kept by `oellm-eval collect`; without it every metric is kept |

## Language filtering (`group[lang]` brackets)

Scope a task group (or super group) to one or more languages by attaching a
`[...]` bracket to its name. Codes inside the bracket may be separated by `,`
or `|`:

```bash
# The applicable subset of the multilingual super group, for one language
oellm-eval schedule --models "m" --task_groups "oellm-multilingual[deu_Latn]"

# A single benchmark, scoped to German
oellm-eval schedule --models "m" --task_groups "sib200-eu[deu_Latn]"

# Different language per benchmark in one run
oellm-eval schedule --models "m" \
    --task_groups "sib200-eu[fra_Latn],flores-200-eu-to-eng[deu_Latn]"
```

Inside the bracket, use the precise canonical `lang_Scri` code (e.g.
`deu_Latn`). Looser spellings such as `de` or `german` are **not** accepted as
input — they are rejected with an error naming the canonical code. (The folding
described below applies only to the benchmarks' own internal spellings when
deriving a task's language, not to what you type in the bracket.)

Languages are **derived in code** — there is no `languages` field to set in the
YAML. A task resolves to a canonical [`lang_Script`](https://en.wikipedia.org/wiki/IETF_language_tag)
code (e.g. `deu_Latn`) from, in order:

1. **`flores200:src-tgt` task names** → the non-English side(s) of the pair.
2. **The `{lang}` value** substituted into a `valid_langs` template (preferred
   for new multilingual groups — see the template expansion above).
3. **The task's `subset`** (e.g. `de`, `german`, `deu_Latn` all fold to
   `deu_Latn`).
4. A **lighteval-style `:lang` name suffix** (e.g. `gpqa_diamond:fi`), used when
   the `subset` is an HF config name that is not a language (`gpqa_diamond`,
   `default`).
5. A **trailing language code in the task name** (e.g. `arc_challenge_mt_de`),
   used only when no `subset` is given.

The normaliser (`oellm/task_groups.py`) folds the many spellings benchmarks use
(`de` / `deu_Latn` / `German` / `deu_latn`) onto one canonical code. To make a
new benchmark's languages filterable, prefer a `valid_langs` template or a
language-coded `subset`; if you introduce a spelling the normaliser doesn't yet
recognise, add it to `_LANG_ALIAS`. The guard test
`tests/test_language_groups.py::test_templated_tasks_all_resolve_to_a_language`
fails if any task in a templated or multilingual group does not resolve to a
language.

A language bracket transparently spans both `lm-eval-harness` and `lighteval`
tasks, since each task carries its own resolved suite. Unknown codes error; a
bracket that matches no task in its group errors; when a bracket lists several
languages and only some are present, the matches are kept and the rest warned
about (some languages simply lack certain benchmarks).

## Custom lighteval tasks

lighteval tasks that are not built into lighteval live in
`oellm/resources/custom_lighteval_tasks/reasoning/reasoning.py` and are passed to every
lighteval run as `--custom-tasks` (override with `--lighteval_custom_tasks` or
`LIGHTEVAL_CUSTOM_TASKS`). The file must expose a `TASKS_TABLE`; lighteval
rejects names that collide with its built-in tasks. Each registry entry's
`dataset`/`subset` must equal the task's `hf_repo`/`hf_subset`, because compute
nodes can only read what was pre-downloaded.

The file also works around two lighteval bugs, for every lighteval run:

- Loading the multilingual tasks (`--load-tasks-multilingual`) lowers float32
  matmul precision for the whole process (huggingface/lighteval#1414), which
  makes long generations from reasoning models degenerate into repetition. The
  file restores full precision (`_restore_matmul_precision`).
- corpus chrF, chrF++ and TER score the first translation alone
  (huggingface/lighteval#1112); the file fixes them while the installed
  lighteval still has the bug.

A file passed with `--lighteval_custom_tasks` replaces it, so it has to copy both
fixes, or long generations degenerate and FLORES chrF++ is wrong again.

`tests/test_custom_lighteval_tasks.py` checks all of this and the prompts and metrics;
it needs lighteval installed, which CI's `eval-base` environment does not have,
so run it locally after changing the file.

The `gpqa-diamond` group is separate from the English-only evalchemy
`GPQADiamond` in the `reasoning` group (sampled, three repeats, its own prompt)
and from lighteval's built-in `gpqa:diamond`. Its English task keeps the
built-in's prompt and answer extraction, its Finnish task those of the LumiOpen
lighteval fork, so the two languages are scored the same way. Both fix the
answer order per question from a hash of the question; the built-in draws it
from the process-global RNG, so it depends on the other tasks in the same run.

The `aime2025`/`aime2026` groups (`maime25:{lang}`, `maime26:{lang}`) follow
the LumiOpen lighteval fork's `maime.py`: its prompts for English, Finnish and
Danish, new ones in the same form for Czech, German, Slovak and Swedish, and
`\boxed{}` answer extraction, scored as greedy pass@1. Generations are capped at
32768 new tokens, and there are no sampled variants (avg@64), which don't fit
through `lighteval accelerate`; see README "Long generations".

## Bits-per-byte on your own text

To measure bits-per-byte (BPB) on held-out text of your own, for example a
validation split of your training data, wrap it in a task built from the
template `oellm/resources/custom_lm_eval_tasks/corpus_bpb/_corpus_bpb_template`:

1. Put the text in a folder of your own as JSONL, Parquet or CSV, one document
   per row. BPB needs raw text: data that only exists as token ids must first
   be decoded with the tokenizer it was made with.
2. Copy the template into that folder as `<task name>.yaml` and fill in the
   three marked parts: the task name, the absolute path of the data file(s), and
   the column holding the text.
3. Schedule it 0-shot with that folder as the task folder:

```bash
oellm-eval schedule --models "my-model" --tasks bpb_my_corpus --n_shot 0 \
    --lm_eval_include_path /path/to/my_bpb_tasks
```

`oellm-eval collect` then reports `bits_per_byte` for the task; lower is better.
lm-eval splits documents longer than the model's context into windows itself.

- `--lm_eval_include_path` replaces the bundled custom tasks for that run, so
  schedule your corpus in a run of its own.
- The task folder is mounted into the container, so keep the data inside it.
  Data elsewhere needs its own mount, e.g.
  `SINGULARITY_ARGS="--rocm --bind /data:/data"` on LUMI.
- Local files need no pre-download. A Hugging Face dataset is not pre-downloaded
  for a task outside `task-groups.yaml`: load it once on the login node with the
  same `HF_HOME` (`datasets.load_dataset(...)`) before scheduling.

## Important: Dataset Requirement

**Except for JudgeArena, you must provide the `dataset` field** (at group or task level) for:
1. **Automatic pre-download** - Compute nodes often lack network access; datasets are cached beforehand
2. **CI testing** - The test suite validates that all datasets in `task-groups.yaml` are accessible

For other suites, tasks without a `dataset` field will not have their data pre-downloaded and are not covered by CI validation. JudgeArena uses `judgearena tasks download` for its task data and scoring files.
