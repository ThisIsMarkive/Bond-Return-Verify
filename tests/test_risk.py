from datetime import date

import pytest

from engine.risk import convexity, modified_duration

S = date(2026, 11, 27)
H = 1e-4  # 1bp


@pytest.mark.parametrize("y", [0.005, 0.0305, 0.07])
@pytest.mark.parametrize("name", ["ktb3", "ktb10"])
def test_fd_duration_convexity(name, y, request):
    b = request.getfixturevalue(name)
    p0, pu, pd = (b.dirty_price(x, S) for x in (y, y + H, y - H))
    fd_dur = (pd - pu) / (2 * H * p0)
    fd_cvx = (pu + pd - 2 * p0) / (H * H * p0)
    assert modified_duration(b, y, S) == pytest.approx(fd_dur, rel=1e-6)
    assert convexity(b, y, S) == pytest.approx(fd_cvx, rel=1e-4)


def test_duration_ordering(ktb3, ktb10):
    assert 2.5 < modified_duration(ktb3, 0.03, S) < 3.0
    assert 8.0 < modified_duration(ktb10, 0.033, S) < 9.0
