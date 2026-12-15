import pytest

from oellm.resources.custom_lm_eval_tasks.pawsx.utils import general_detokenize


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Excerpts from the official PAWS-X test splits.
        ('bedeutet "sehr einfach" und', 'bedeutet "sehr einfach" und'),  # de 244
        ('"Angel Eyes" ist', '"Angel Eyes" ist'),  # de 68
        ('single "Steel Monkey" a', 'single "Steel Monkey" a'),  # fr 305
        ('El "Fallbeil" se', 'El "Fallbeil" se'),  # es 48
        ('de " Black Adam ", publié', 'de "Black Adam", publié'),  # fr 28
        ('one " two " and " three "', 'one "two" and "three"'),
        ('„Most Humorous" und „Most Talented"', '„Most Humorous" und „Most Talented"'),
        ('one " two', 'one " two'),
    ],
)
def test_quote_spacing(text, expected):
    assert general_detokenize(text) == expected
