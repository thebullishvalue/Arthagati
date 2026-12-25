"""What the tape prints, and that no profile record claims more than it measured."""

import pytest

from config import PREDICTOR_PROFILES, PROFILE_MEASUREMENT_CONTEXT
from ui.components import _tape_move
from validation import VERDICT_ABOVE


@pytest.mark.parametrize("column, prev, last, expected", [
    ("US_TERM_SPREAD", -0.10, 0.05, (1, "15.0 bp")),
    ("US_TERM_SPREAD", -0.10, -0.20, (-1, "10.0 bp")),
    ("IN10Y", 7.238, 7.268, (1, "3.0 bp")),
    ("AD_RATIO", 1.08, 0.61, (-1, "0.47")),
    ("NIFTY", 25526.0, 25280.4, (-1, "0.96%")),
    ("REPO", 5.25, 5.25, (0, "0.0 bp")),
])
def test_tape_direction_and_units(column, prev, last, expected):
    assert _tape_move(column, prev, last) == expected


def test_no_record_behind_pe_is_called_above_it():
    for spec in PREDICTOR_PROFILES.values():
        m = spec["measured"]
        if m["holdout_rho"] < PROFILE_MEASUREMENT_CONTEXT["baseline_rho"]:
            assert m["verdict"] != VERDICT_ABOVE
