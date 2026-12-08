"""Multilingual GPQA Diamond and AIME, contributed by LumiOpen (AMD Silo AI).

Loaded by lighteval through ``--custom-tasks``; every task name ends in
``:<iso639-1>`` so oellm-eval can resolve its language.

- ``gpqa_diamond:{lang}``: GPQA Diamond, generative with letter extraction.
  English is ``Idavidrein/gpqa`` (gated), Finnish is the professionally
  post-edited ``LumiOpen/GPQA-FI``.
- ``maime25:{lang}`` / ``maime26:{lang}``: AIME 2025 / 2026. English uses the
  original problems; other languages use the professionally translated,
  native-reviewed ``LumiOpen/mAIME2025`` and ``LumiOpen/mAIME2026``. One greedy
  pass, scored as pass@1.

The GPQA prompt and metric are lighteval's ``gpqa:diamond`` for English and the
LumiOpen lighteval fork's ``gpqa-fi:diamond`` (``gpqa_fi.py``) for Finnish; the
AIME prompts are the fork's ``maime.py`` for English, Finnish and Danish, with
lighteval's ``\\boxed{}`` answer extraction. Deliberate changes:

- Only the native (``lighteval accelerate``) backend is wired; oellm-eval never
  runs the inspect-ai backend.
- The GPQA answer order is derived from a hash of the question instead of the
  process-global RNG. lighteval seeds that RNG once per run and every prompt
  draws from it in turn, so a question's letter depends on which other tasks
  and samples were built before it in the same run. With the hash, a question
  gets the same letter in every run.
- AIME generations are capped at 32768 new tokens instead of running to the
  model's context length, and there are no sampled variants (avg@64, G-Pass@k):
  through ``lighteval accelerate`` even two samples per problem ran out of memory
  for an 8B reasoning model on a 256 GB GPU.

lighteval imports this file in every run, so it also fixes two lighteval bugs
for every lighteval task: the process-wide float32 matmul precision that
loading the multilingual tasks lowers (``_restore_matmul_precision``), and
corpus chrF, chrF++ and TER (``_fix_corpus_translation_metrics``).
"""

import hashlib
import importlib
import logging
import math
import random
from string import ascii_uppercase
from textwrap import dedent

import numpy as np
import torch
from lighteval.metrics.dynamic_metrics import MultilingualExtractiveMatchMetric
from lighteval.metrics.metrics import Metrics
from lighteval.metrics.metrics_corpus import CorpusLevelTranslationMetric
from lighteval.metrics.metrics_sample import PassAtK
from lighteval.metrics.sample_preparator import GenerativeCorpusMetricInput
from lighteval.metrics.utils.extractive_match_utils import IndicesExtractionConfig
from lighteval.metrics.utils.metric_utils import SampleLevelMetric, SamplingMethod
from lighteval.tasks.lighteval_task import LightevalTaskConfig
from lighteval.tasks.requests import Doc
from lighteval.utils.language import Language
from lighteval.utils.utils import as_list

logger = logging.getLogger(__name__)

MAX_NEW_TOKENS = 32768

# --- float32 matmul precision -----------------------------------------------


def _restore_matmul_precision() -> None:
    """Undo lighteval's process-wide float32 matmul precision change.

    oellm-eval runs lighteval with --load-tasks-multilingual, which imports
    lighteval's swiss_legal metrics; on a GPU that module calls
    torch.set_float32_matmul_precision("medium") for the whole process
    (huggingface/lighteval#1414, fix proposed in #1415). transformers keeps some
    float32 matmuls in bf16 models, and with reduced precision long generations
    degenerate into repetition: Qwen3-8B on AIME 2025 (en) scored 0.033 with it
    and 0.667 without. The module is imported here first, so its side effect has
    run whatever order lighteval loads the task files in, and is then undone.
    Accelerate turns TF32 back on if its dynamo backend is enabled
    (ACCELERATE_DYNAMO_BACKEND), which oellm-eval does not do.
    """
    try:
        importlib.import_module("lighteval.tasks.multilingual.tasks.swiss_legal.metrics")
    except ImportError:  # lighteval without its multilingual extras
        pass
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


_restore_matmul_precision()

# --- AIME -------------------------------------------------------------------

# en/fi/da are verbatim from the LumiOpen fork's maime.py (its English differs
# from lighteval's aime25 by one space); cs/de/sk/sv are new, in the same form.
AIME_PROMPTS = {
    "en": dedent("""
Solve the following math problem efficiently and clearly. The last line of your response should be of the following format: 'Therefore, the final answer is: $\\boxed{{ANSWER}}$. I hope it is correct' (without quotes) where ANSWER is just the final number or expression that solves the problem. Think step by step before answering.

{prompt}
"""),
    "fi": dedent("""
Ratkaise seuraava matemaattinen tehtävä tehokkaasti ja selkeästi.
Vastauksesi viimeisen rivin tulee olla seuraavassa muodossa:
'Näin ollen lopullinen vastaus on: $\\boxed{{ANSWER}}$. Toivottavasti se on oikein'
(ilman lainausmerkkejä), jossa ANSWER on pelkästään lopullinen luku tai lauseke,
joka ratkaisee tehtävän. Ajattele vaiheittain ennen vastaamista.

{prompt}
"""),
    "da": dedent("""
Løs følgende matematiske problem korrekt og effektivt.
Den sidste linje i dit svar skal være i følgende format:
'Derfor er det endelige svar: $\\boxed{{ANSWER}}$. Jeg håber, det er korrekt'
(uden anførselstegn), hvor ANSWER kun er den endelige løsning. Tænk trin for trin, før du svarer.

{prompt}
"""),
    "cs": dedent("""
Vyřeš následující matematickou úlohu efektivně a srozumitelně.
Poslední řádek tvé odpovědi musí mít následující formát:
'Konečná odpověď tedy je: $\\boxed{{ANSWER}}$. Doufám, že je správně'
(bez uvozovek), kde ANSWER je pouze výsledné číslo nebo výraz, který úlohu řeší. Před odpovědí přemýšlej krok za krokem.

{prompt}
"""),
    "de": dedent("""
Löse die folgende mathematische Aufgabe effizient und klar.
Die letzte Zeile deiner Antwort muss folgendes Format haben:
'Daher ist die endgültige Antwort: $\\boxed{{ANSWER}}$. Ich hoffe, sie ist richtig'
(ohne Anführungszeichen), wobei ANSWER nur die endgültige Zahl oder der endgültige Ausdruck ist, der die Aufgabe löst. Denke Schritt für Schritt nach, bevor du antwortest.

{prompt}
"""),
    "sk": dedent("""
Vyrieš nasledujúcu matematickú úlohu efektívne a zrozumiteľne.
Posledný riadok tvojej odpovede musí mať nasledujúci formát:
'Konečná odpoveď teda je: $\\boxed{{ANSWER}}$. Dúfam, že je správna'
(bez úvodzoviek), kde ANSWER je iba výsledné číslo alebo výraz, ktorý úlohu rieši. Pred odpoveďou premýšľaj krok za krokom.

{prompt}
"""),
    "sv": dedent("""
Lös följande matematiska problem effektivt och tydligt.
Den sista raden i ditt svar ska ha följande format:
'Därför är det slutgiltiga svaret: $\\boxed{{ANSWER}}$. Jag hoppas att det är rätt'
(utan citattecken), där ANSWER endast är det slutgiltiga talet eller uttrycket som löser problemet. Tänk steg för steg innan du svarar.

{prompt}
"""),
}

# Source per (year, language): (hf_repo, hf_subset, split, question field, answer field).
_AIME_ORIGINAL = {
    "maime25": ("yentinglin/aime_2025", "default", "train", "problem", "answer"),
    "maime26": ("math-ai/aime26", "default", "test", "problem", "answer"),
}
_AIME_TRANSLATED_REPO = {"maime25": "LumiOpen/mAIME2025", "maime26": "LumiOpen/mAIME2026"}
AIME_LANGUAGES = {
    "maime25": ["en", "cs", "da", "de", "fi", "sk", "sv"],
    "maime26": ["en", "da", "fi"],
}

# One greedy pass, as lighteval's aime25 and the fork's maime25:{lang} score it.
AIME_METRICS = [Metrics.pass_at_k_math(sample_params={"k": 1, "n": 1})]


def _aime_source(year: str, lang: str) -> tuple[str, str, str, str, str]:
    if lang == "en":
        return _AIME_ORIGINAL[year]
    return (
        _AIME_TRANSLATED_REPO[year],
        f"{lang}_combined",
        "test",
        "question",
        "solution",
    )


def _aime_prompt_fn(lang: str, question_field: str, answer_field: str):
    template = AIME_PROMPTS[lang]

    def aime_prompt(line, task_name: str = None):
        return Doc(
            task_name=task_name,
            query=template.format(prompt=line[question_field]),
            choices=[str(line[answer_field])],
            gold_index=0,
        )

    return aime_prompt


def _aime_tasks() -> list[LightevalTaskConfig]:
    tasks = []
    for year, languages in AIME_LANGUAGES.items():
        for lang in languages:
            repo, subset, split, question_field, answer_field = _aime_source(year, lang)
            tasks.append(
                LightevalTaskConfig(
                    name=f"{year}:{lang}",
                    prompt_function=_aime_prompt_fn(lang, question_field, answer_field),
                    hf_repo=repo,
                    hf_subset=subset,
                    hf_avail_splits=[split],
                    evaluation_splits=[split],
                    few_shots_split=None,
                    few_shots_select=None,
                    generation_size=MAX_NEW_TOKENS,
                    metrics=AIME_METRICS,
                    # lighteval's default () breaks its non-chat-template path,
                    # which prepends a list to the stop sequences.
                    stop_sequence=[],
                    version=1,
                )
            )
    return tasks


# --- GPQA Diamond -----------------------------------------------------------

# en is verbatim from lighteval's gpqa:diamond; fi from the LumiOpen fork.
GPQA_INSTRUCTIONS = {
    "en": "Answer the following multiple choice question. The last line of your response should be of the following format: 'Answer: $LETTER' (without quotes) where LETTER is one of ABCD. Think step by step before answering.",
    "fi": "Vastaa seuraavaan monivalintakysymykseen. Vastauksesi viimeisen rivin tulee olla muotoa: 'Vastaus: $KIRJAIN' (ilman lainausmerkkejä), jossa KIRJAIN on A, B, C tai D. Ajattele vaihe vaiheelta ennen vastaamista.",
}
_GPQA_SOURCE = {
    "en": ("Idavidrein/gpqa", "gpqa_diamond"),
    "fi": ("LumiOpen/GPQA-FI", "default"),
}
_GPQA_LANGUAGE = {"en": Language.ENGLISH, "fi": Language.FINNISH}


def _gold_index(question: str) -> int:
    """Position of the correct answer, fixed per question across runs and processes."""
    seed = int.from_bytes(hashlib.sha256(question.strip().encode()).digest()[:8], "big")
    return random.Random(seed).randint(0, 3)


def _gpqa_choices(record) -> tuple[list[str], int]:
    gold_index = _gold_index(record["Question"])
    choices = [
        record["Incorrect Answer 1"],
        record["Incorrect Answer 2"],
        record["Incorrect Answer 3"],
    ]
    choices.insert(gold_index, record["Correct Answer"])
    return [choice.strip() for choice in choices], gold_index


def _gpqa_prompt_fn(lang: str):
    instruction = GPQA_INSTRUCTIONS[lang]

    def gpqa_prompt(line, task_name: str = None):
        choices, gold_index = _gpqa_choices(line)
        query = f"{instruction}\n\n{line['Question'].strip()}\n\n" + "\n".join(
            f"{letter}) {choice}"
            for letter, choice in zip(
                ascii_uppercase[: len(choices)], choices, strict=True
            )
        )
        return Doc(
            task_name=task_name,
            query=query,
            choices=list(ascii_uppercase[: len(choices)]),
            gold_index=gold_index,
            instruction=instruction,
        )

    return gpqa_prompt


def _gpqa_pass_at_1(language: Language) -> SampleLevelMetric:
    """lighteval's gpqa_instruct_pass_at_k with language-specific answer anchors."""
    letters = IndicesExtractionConfig(
        prefix_for_extraction="NativeLetters", try_extract_without_anchor=True
    )
    return SampleLevelMetric(
        metric_name="gpqa_pass@k",
        sample_level_fn=PassAtK(
            sample_scoring_function=MultilingualExtractiveMatchMetric(
                language=language,
                gold_extraction_target=[letters],
                pred_extraction_target=[letters],
                precision=6,
            ),
        ),
        category=SamplingMethod.GENERATIVE,
        corpus_level_fn=np.mean,
        higher_is_better=True,
    )(sample_params={"k": 1})


def _gpqa_tasks() -> list[LightevalTaskConfig]:
    tasks = []
    for lang, (repo, subset) in _GPQA_SOURCE.items():
        language = _GPQA_LANGUAGE[lang]
        tasks.append(
            LightevalTaskConfig(
                name=f"gpqa_diamond:{lang}",
                prompt_function=_gpqa_prompt_fn(lang),
                hf_repo=repo,
                hf_subset=subset,
                hf_avail_splits=["train"],
                evaluation_splits=["train"],
                few_shots_split=None,
                few_shots_select=None,
                generation_size=MAX_NEW_TOKENS,
                metrics=[_gpqa_pass_at_1(language)],
                stop_sequence=[],
                # 2: full matmul precision (_restore_matmul_precision). The version
                # is part of lighteval's cache key, so generations cached at
                # reduced precision are not reused.
                version=2,
            )
        )
    return tasks


TASKS_TABLE = _aime_tasks() + _gpqa_tasks()

# --- Corpus chrF, chrF++ and TER ---------------------------------------------

# lighteval passes sacrebleu one reference stream for BLEU but one per sentence
# for chrF, chrF++ and TER, so those score the first translation alone
# (huggingface/lighteval#1112).
_TRANSLATION_METRICS = ("chrf", "chrf++", "ter")


def _scores_first_translation_only(metric_type: str) -> bool:
    """Whether lighteval still has the bug for *metric_type*."""
    items = [
        GenerativeCorpusMetricInput(
            golds=["The cat sat on the mat."], preds=["The cat sat on the mat."]
        ),
        GenerativeCorpusMetricInput(
            golds=["A dog ran through the park."], preds=["It rained all day long."]
        ),
    ]
    metric = CorpusLevelTranslationMetric(metric_type)
    corpus = metric.get_metric().corpus_score(
        hypotheses=[item.preds[0] for item in items],
        references=[[item.golds[0] for item in items]],
    )
    return not math.isclose(metric.compute_corpus(items), corpus.score)


def _fix_corpus_translation_metrics() -> None:
    """Give the broken metrics lighteval's BLEU handling: one reference stream."""
    broken = {t for t in _TRANSLATION_METRICS if _scores_first_translation_only(t)}
    if not broken:
        return
    compute_corpus = CorpusLevelTranslationMetric.compute_corpus

    def fixed_compute_corpus(self, items):
        if self.metric_type not in broken:
            return compute_corpus(self, items)
        golds = [[item.golds[0] for item in items]]
        preds = [as_list(item.preds)[0] for item in items]
        score = self.get_metric().corpus_score(hypotheses=preds, references=golds)
        return float(score.score)

    CorpusLevelTranslationMetric.compute_corpus = fixed_compute_corpus
    logger.warning(
        "oellm-eval: lighteval scores %s on the first translation alone "
        "(huggingface/lighteval#1112); scoring them on every translation instead.",
        ", ".join(sorted(broken)),
    )


_fix_corpus_translation_metrics()
