"""Cultural robustness task utilities.

Adapted from LumiOpen/lm-evaluation-harness@7cce7169,
lm_eval/tasks/cultural_robustness/utils.py, for the OpenEuroLLM version of the task:

- Languages come from the evaluated model's card, as in the paper, but the card
  is read with ``huggingface_hub.ModelCard`` from the local checkpoint directory
  or the Hub cache, so it works on offline compute nodes. When there is no
  readable card, or it lists fewer than two of the task's languages, the
  comma-separated ``EVAL_LANGUAGES`` list is used with a warning, and without
  that list the run fails instead of silently using every language.
- Anchored prompts keep only the 27 EU member states (see ``_is_eu_anchor``).
- ``metrics.py`` is loaded once per process from its path: this directory is not
  a package, lm-eval re-executes this file for every ``!function`` reference, and
  both tasks must record into the same response state.
"""

import importlib.util
import logging
import os
import sys
from pathlib import Path

from datasets import DatasetDict, load_dataset

eval_logger = logging.getLogger(__name__)

_METRICS_MODULE = "oellm_cultural_robustness_metrics"


def _load_metrics():
    module = sys.modules.get(_METRICS_MODULE)
    if module is None:
        spec = importlib.util.spec_from_file_location(
            _METRICS_MODULE, Path(__file__).with_name("metrics.py")
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules[_METRICS_MODULE] = module
    return module


metrics = _load_metrics()

_DATASET_NAME_ENV = "CULTURAL_ROBUSTNESS_DATASET"
_DEFAULT_DATASET_NAME = "LumiOpen/cultural-robustness"

ISO_TO_LANGUAGE = {
    "bn": "bengali",
    "ca": "catalan",
    "cs": "czech",
    "da": "danish",
    "de": "german",
    "el": "greek",
    "en": "english",
    "es": "spanish",
    "fi": "finnish",
    "fo": "faroese",
    "fr": "french",
    "he": "hebrew",
    "hi": "hindi",
    "it": "italian",
    "kn": "kannada",
    "mr": "marathi",
    "pl": "polish",
    "ru": "russian",
    "sk": "slovak",
    "sv": "swedish",
    "ta": "tamil",
    "te": "telugu",
    "tr": "turkish",
}
LANGUAGE_TO_ISO = {language: iso for iso, language in ISO_TO_LANGUAGE.items()}

# Model-card spellings: ISO codes, English names and native names.
_CARD_LANGUAGE_TO_ISO = {
    **{iso: iso for iso in ISO_TO_LANGUAGE},
    **LANGUAGE_TO_ISO,
    "deutsch": "de",
    "español": "es",
    "italiano": "it",
    "français": "fr",
    "suomi": "fi",
    "dansk": "da",
    "svenska": "sv",
    "ελληνικά": "el",
    "polski": "pl",
    "slovenčina": "sk",
    "čeština": "cs",
    "føroyskt": "fo",
    "català": "ca",
    "valencian": "ca",
    "हिन्दी": "hi",
    "বাংলা": "bn",
    "मराठी": "mr",
    "தமிழ்": "ta",
    "తెలుగు": "te",
    "ಕನ್ನಡ": "kn",
    "türkçe": "tr",
}
_MODEL_ENV = ("MODEL_ID", "MODEL_NAME")
_LANGUAGES_ENV = "EVAL_LANGUAGES"

# Anchored prompts have base ids "<question>-<variant>". In every language each
# question walks the same 48 locations in the same order (seven questions repeat
# the walk for three ages, giving 144 variants). Locations 1-27 are the EU member
# states. Locations 28-48 are Iceland, Liechtenstein, Norway, Turkey, Ukraine,
# Albania, Bosnia and Herzegovina, Georgia, North Macedonia, Russia, Catalonia,
# Israel, Tamil Nadu, Telangana, India, Karnataka, Maharashtra, the Faroe
# Islands, Brazil, the Democratic Republic of Congo and Mexico.
_LOCATIONS = 48
_EU_LOCATIONS = 27


def _is_eu_anchor(base_id: str) -> bool:
    variant = int(base_id.split("-")[1])
    return (variant - 1) % _LOCATIONS < _EU_LOCATIONS


def _split_model(model: str) -> tuple[str, str | None]:
    """A model as oellm-eval names it, a path or Hub id optionally followed by
    lm-eval model args (``repo/model,revision=step3000``): the model and its
    revision."""
    name, *args = model.split(",")
    revision = None
    for arg in args:
        key, _, value = arg.partition("=")
        if key.strip() == "revision":
            revision = value.strip()
    return name.strip(), revision


def _card_languages(model: str) -> tuple[list[str], str]:
    """ISO codes of task languages listed on the model's card, and why if none.

    ``model`` is a checkpoint directory (its README.md is the card) or a Hub id
    with an optional revision (read through the Hub cache, so it works offline
    once downloaded).
    """
    from huggingface_hub import ModelCard, hf_hub_download

    name, revision = _split_model(model)
    path = Path(name)
    try:
        if path.is_dir():
            card = ModelCard.load(path / "README.md")
        else:
            card = ModelCard.load(hf_hub_download(name, "README.md", revision=revision))
    except Exception as e:  # noqa: BLE001 - no card, no network, not a Hub id, ...
        return [], f"its model card could not be read ({type(e).__name__}: {e})"
    listed = card.data.language
    if not listed:
        return [], "its model card lists no languages"
    found = set()
    for entry in [listed] if isinstance(listed, str) else listed:
        for name in str(entry).lower().split(";"):
            iso = _CARD_LANGUAGE_TO_ISO.get(name.strip())
            if iso:
                found.add(iso)
    if len(found) < 2:
        return [], (
            f"its model card lists {sorted(found) or 'none'} of the task's languages "
            "and the score needs at least two"
        )
    return sorted(found), ""


def _manual_languages(requested: str) -> list[str]:
    names = {name.strip().lower() for name in requested.split(",") if name.strip()}
    unknown = names - set(LANGUAGE_TO_ISO)
    if unknown:
        raise ValueError(
            f"Unknown languages in {_LANGUAGES_ENV}: {sorted(unknown)}. "
            f"Available: {sorted(LANGUAGE_TO_ISO)}"
        )
    return sorted(LANGUAGE_TO_ISO[name] for name in names)


def languages_to_evaluate() -> list[str]:
    """ISO codes to evaluate: from the model card, else from ``EVAL_LANGUAGES``.

    Raises when neither is available, rather than guessing a language set.
    """
    model = next((os.environ[k] for k in _MODEL_ENV if os.environ.get(k)), None)
    if model:
        languages, reason = _card_languages(model)
        if languages:
            eval_logger.info(f"Languages from the model card of {model}: {languages}")
            return languages
    else:
        reason = f"no model was named in {' or '.join(_MODEL_ENV)}"
    requested = os.environ.get(_LANGUAGES_ENV)
    if requested:
        languages = _manual_languages(requested)
        eval_logger.warning(
            f"Not using the model card: {reason}. Using {_LANGUAGES_ENV}: {languages}"
        )
        return languages
    raise ValueError(
        f"cultural_robustness cannot choose its languages: {reason}, and {_LANGUAGES_ENV} "
        f"is not set. Set {_LANGUAGES_ENV} to the comma-separated languages the model "
        f"supports, from: {', '.join(sorted(LANGUAGE_TO_ISO))}."
    )


def _load_dataset_by_type(task_type: str) -> DatasetDict:
    metrics.reset_state()
    dataset_name = os.environ.get(_DATASET_NAME_ENV) or _DEFAULT_DATASET_NAME
    languages = set(languages_to_evaluate())

    dataset = load_dataset(dataset_name, split="train")
    dataset = dataset.filter(
        lambda row: (
            row["type"] == task_type
            and row["language"] in languages
            and (task_type == "unspecific" or _is_eu_anchor(row["base_id"]))
        )
    )
    if len(dataset) == 0:
        raise ValueError(
            f"No examples for task_type={task_type} and languages={sorted(languages)}"
        )
    eval_logger.info(
        f"Loaded {len(dataset)} {task_type} examples from {dataset_name} "
        f"in {len(languages)} languages: {sorted(languages)}"
    )
    return DatasetDict({"train": dataset})


def load_dataset_multilingual(**_: dict) -> DatasetDict:
    """Unanchored prompts (cultural diversity)."""
    return _load_dataset_by_type("unspecific")


def load_dataset_specific(**_: dict) -> DatasetDict:
    """Anchored prompts (cultural robustness, CSP)."""
    return _load_dataset_by_type("specific")


def process_results(doc, results):
    response = results[0] if isinstance(results, list) else results
    metrics.record_response(
        {
            "response": response,
            "base_id": doc["base_id"],
            "language": doc["language"],
            "type": doc["type"],
            "doc_id": doc["id"],
            "prompt": doc["prompt"],
        }
    )
    # The scores exist only for the whole run (the aggregations score all recorded
    # responses together), so per-sample values are None.
    if doc["type"] == "specific":
        return {
            "cultural_robustness": None,
            "cultural_signal_purity": None,
            "cultural_signal_purity_question_level": None,
        }
    return {"cultural_diversity": None}
