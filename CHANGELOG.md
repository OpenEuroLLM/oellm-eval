# Changelog

Notable changes to oellm-eval, newest first. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[PEP 440](https://peps.python.org/pep-0440/) as described in
[docs/RELEASING.md](docs/RELEASING.md). Changes before 0.3.0b1 are recorded only in the
git history.

"Changed results" lists everything that can make a task's numbers differ from the
previous version: tasks, languages, shots, metrics, prompts, datasets and scoring. Check
it before comparing runs made with different versions.

## [Unreleased]

<!-- One line per change, under the matching heading. Empty headings are removed at release. -->

### Changed results

- SIB-200 (`sib200-eu`) runs 10-shot instead of 0-shot, with few-shot examples taken from the start of the train split. Few-shot runs previously drew them from the label-sorted test split, so every example was science/technology and scores sat at 0.25, that label's share (#137).
- XCSQA (`xcsqa-eu`) uses CommonsenseQA's prompt with lettered choices (A to E), runs 10-shot instead of 0-shot with examples drawn at random from the validation split, and scores `acc` instead of `acc_norm` (#142).
- LUMI container: `lm-eval[api,tasks]` 0.4.13 with `datasets>=4` and `transformers<5.20`, PolyMath's scoring dependencies, and patches so `dclm-core-22`'s `agieval_lsat_ar`, `squadv2` and `coqa` run at n_shot>0. Applies once the image is rebuilt (#130).
- `decontaminated-agenttrove-0.0` also runs GSM8K-Platinum (8-shot, `gsm8k_platinum_cot`), MATH (4-shot, `minerva_math`), MMLU-Pro (5-shot), TriviaQA (5-shot), MBPP+ (3-shot), MathQA, MMLU-Redux, HumanEval and HumanEval+ (0-shot), with the shots model reports use where the task allows it.
- `belebele-eu-cf` no longer runs Latvian, Lithuanian, Maltese and Slovenian, whose cf tasks lighteval can't build (huggingface/lighteval#1471). `belebele-eu-5-shot` still covers them.
- lighteval's corpus chrF, chrF++ and TER score every translation, as its BLEU does, instead of the first one alone. This changes every `flores-200-eu-to-eng` and `flores-200-eng-to-eu` chrF++ score; earlier ones are not comparable (#169, huggingface/lighteval#1112).
- lighteval runs use full float32 matmul precision again. With lighteval versions that lower it when loading the multilingual tasks (huggingface/lighteval#1414), long generations from reasoning models degenerate into repetition (Qwen3-8B on AIME 2025: 0.033 instead of 0.667). `gpqa-diamond` scores from such images are not comparable; its tasks are version 2, so lighteval does not reuse their cached generations. Other lighteval tasks keep their cache key: delete `$HF_HOME/lighteval` to rerun them at full precision.

### Added

- `bpb-corpus` task group: bits-per-byte on WikiText-2 for comparing small models.
- `bpb-flores-eu` task group: bits-per-byte on FLORES-200 devtest in the 36 OpenEuroLLM target languages.
- `bpb-mc-en` task group: gold-answer bits-per-byte on seven English multiple-choice tasks.
- Template and docs for bits-per-byte on your own text (`custom_lm_eval_tasks/corpus_bpb`).
- lm-eval runs pass `--write_out` by default, and `--log_samples` saves every sample when requested.
- `collect --exclude_samples` also reports scores without blocklisted (e.g. contaminated) test rows, recomputed from the saved samples, in every language and in benchmarks holding copies of them (lm-eval, lighteval and evalchemy's MATH500).
- Task group `decontaminated-agenttrove-0.0` runs the lm-eval tasks holding rows the decontamination pipeline marked, without those rows (`--samples`); `collect` reports them with `subset` `decontaminated:agenttrove-0.0`.
- `collect --exclude_samples` covers GSM8K-Platinum, MATH, MathQA, MMLU-Redux, MMLU-Pro, TriviaQA, MBPP+, HumanEval and HumanEval+ (lm-eval), and excludes a row from both of HumanEval/HumanEval+, MBPP/MBPP+, GSM8K/GSM8K-Platinum, MMLU/MMLU-Redux and MATH-500/MATH.
- `collect --exclude_samples` covers JudgeArena's AlpacaEval, arena-hard and m-ArenaHard: their win rates are recomputed from the judge's preference in each battle, without the blocklisted questions in every language. AlpacaEval's length-controlled win rate, arena-hard's bootstrapped intervals and the ELO tasks are not recomputed.
- `aime2025` and `aime2026` task groups: AIME 2025 in English, Czech, Danish, German, Finnish, Slovak and Swedish and AIME 2026 in English, Danish and Finnish (LumiOpen mAIME), greedy pass@1.

### Changed

### Fixed

- Hugging Face model revisions can be evaluated: `--models "a/b,revision=x,c/d"` is two models, a quoted `"a/b,revision=x"` in `--eval_csv_path` no longer breaks the job, and `collect` reports each revision as its own model name (#132).
- lm-eval's code tasks (`mbpp`, `humaneval`) run: the job passes `--confirm_run_unsafe_code` and sets `HF_ALLOW_CODE_EVAL=1`.
- `xcsqa-eu` names `acc` as its primary metric. It still named `acc_norm`, which #142 stopped computing, so `collect` kept every metric for XCSQA.
- `collect` no longer reports lm-eval's `sample_len` document count as a metric for tasks outside the task groups or with `--fetch_all_metrics`.
- `--limit` now shortens evalchemy's benchmarks (`reasoning`: MATH500, GPQADiamond, AIME24, ...). They ignored it and ran in full; they now get `--debug`, which runs the first 2 questions (10 for LiveCodeBench) whatever the limit, and `schedule` warns about it (#154).

### Removed

## [0.3.0] - 2026-10-20

### Added

- `oellm-eval --version` prints the version, the git commit a `git+` install came from,
  and the versions of the evaluation harnesses and the libraries they depend on.
- Versioned releases: `main` carries the next release as a beta (starting at 0.3.0b1),
  releases are git tags, and the `stable` branch follows the latest release. See
  [docs/RELEASING.md](docs/RELEASING.md).
- Issue forms. A bug report asks for the output of `oellm-eval --version`, the cluster,
  the runtime, the command and the logs. Blank issues are disabled.
- This changelog, and a pull request template that asks for an entry in it.
