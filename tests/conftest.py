from datetime import date

import pytest

from engine.bond import FixedRateBond
from engine.curve import LinearCurve


@pytest.fixture
def ktb3() -> FixedRateBond:
    return FixedRateBond("KTB3Y", date(2026, 9, 10), date(2029, 9, 10), 0.0300)


@pytest.fixture
def ktb10() -> FixedRateBond:
    return FixedRateBond("KTB10Y", date(2026, 6, 10), date(2036, 6, 10), 0.0325)


@pytest.fixture
def curve() -> LinearCurve:
    return LinearCurve([0.25, 1, 2, 3, 5, 10, 20], [0.0320, 0.0310, 0.0305, 0.0305, 0.0315, 0.0330, 0.0325])
