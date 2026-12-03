import pytest

from pitbuddy.geometry import pct_distance, pct_in_span


def test_pct_in_span_plain() -> None:
    assert pct_in_span(0.25, 0.20, 0.30)
    assert not pct_in_span(0.31, 0.20, 0.30)


def test_pct_in_span_wraps() -> None:
    assert pct_in_span(0.98, 0.95, 0.04)
    assert pct_in_span(0.02, 0.95, 0.04)
    assert not pct_in_span(0.5, 0.95, 0.04)


def test_pct_distance_wraps() -> None:
    assert pct_distance(0.97, 0.03) == pytest.approx(0.06)
    assert pct_distance(0.10, 0.30) == pytest.approx(0.20)


def test_pct_in_span_half_open() -> None:
    assert pct_in_span(0.20, 0.20, 0.30)
    assert not pct_in_span(0.30, 0.20, 0.30)


def test_pct_in_span_start_finish_endpoints() -> None:
    assert pct_in_span(1.0, 0.0, 0.05)  # 1.0과 0.0은 같은 위치
    assert pct_in_span(0.99, 0.95, 1.0)
    assert not pct_in_span(0.0, 0.95, 1.0)


def test_pct_in_span_full_lap() -> None:
    assert pct_in_span(0.5, 0.0, 1.0)
    assert pct_in_span(0.0, 0.0, 1.0)
