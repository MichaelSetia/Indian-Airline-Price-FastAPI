from typing import get_args

import pytest

from app.predictor import InvalidErrorInput, Predictor
from app.schema import PredictRequest

VALID = {
    "airline": "Vistara", "source_city": "Delhi", "destination_city": "Mumbai",
    "departure_time": "Morning", "arrival_time": "Afternoon", "stops": "zero",
    "class": "Economy", "duration": 2.17, "days_left": 20,
}


@pytest.fixture(scope="module")
def predictor():
    return Predictor()


def test_golden_value(predictor):
    assert predictor.predict(VALID) == pytest.approx(2688.2, abs=0.01)


def test_unknown_class_is_rejected_not_priced_as_business(predictor):
    with pytest.raises(InvalidErrorInput, match="Unknown class"):
        predictor.predict({**VALID, "class": "economy"})


def test_missing_feature_is_rejected(predictor):
    payload = {key: val for key, val in VALID.items() if key != "airline"}
    with pytest.raises(InvalidErrorInput, match="Missing"):
        predictor.predict(payload)


def test_nan_duration_is_rejected(predictor):
    with pytest.raises(InvalidErrorInput, match="duration"):
        predictor.predict({**VALID, "duration": float("nan")})


def test_schema_categories_match_metadata(predictor):
    for name, allowed in predictor.metadata["categories"].items():
        field_name = "class_" if name == "class" else name
        annotation = PredictRequest.model_fields[field_name].annotation
        assert set(get_args(annotation)) == set(allowed), name