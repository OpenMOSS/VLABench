from pathlib import Path
from runpy import run_path


# Load the scoring helpers without importing the optional model backends.
utils = Path(__file__).resolve().parents[1] / "VLABench" / "evaluation" / "utils.py"
get_final_score = run_path(str(utils))["get_final_score"]


def press(button):
    return {"name": "press", "params": {"target_entity_name": button}}


def test_perfect_prediction_gets_full_score():
    sequence = [press("red"), press("blue")]
    scores = get_final_score(sequence, sequence, "Sequential")
    assert scores["total_score"] == 100


def test_reversed_presses_lose_only_the_order_component():
    sequence = [press("red"), press("blue")]
    prediction = list(reversed(sequence))
    scores = get_final_score(sequence, prediction, "Sequential")
    assert scores["skill_with_entity_match_score"] == 100
    assert scores["exact_match_score"] == 0
    assert scores["total_score"] == 90
