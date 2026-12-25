import pytest

from spamdetector.predictor import CLASSICAL, predict

SPAM = "URGENT! You have won a £900 prize. Call 09061701461 now to claim."
HAM = "Hey, are we still on for dinner at 8?"


@pytest.mark.parametrize("model", CLASSICAL)
def test_model_separates_obvious_examples(model):
    spam, ham = predict([SPAM, HAM], model)
    assert (spam["label"], ham["label"]) == ("spam", "ham")
    assert 0 <= ham["spam_probability"] < spam["spam_probability"] <= 1


def test_unknown_model_is_rejected():
    with pytest.raises(ValueError):
        predict([HAM], "Random Forest")
