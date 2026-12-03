import pytest

from pitbuddy.messages import TEMPLATE_PARAMS, Message, Priority


def _msg(template_id: str, params: dict[str, int | float]) -> Message:
    return Message(template_id, params, Priority.COACHING, "light", 0.0, 60.0, 0.5, 2)


def test_known_template_requires_its_params() -> None:
    with pytest.raises(ValueError, match="distance_m"):
        _msg("coach.brake_early", {"corner": 3, "loss_s": 0.31})


def test_known_template_rejects_extra_params() -> None:
    with pytest.raises(ValueError, match="speed_kmh"):
        _msg("coach.time_loss", {"corner": 3, "loss_s": 0.31, "speed_kmh": 4})


def test_valid_message() -> None:
    m = _msg("coach.brake_early", {"corner": 3, "loss_s": 0.31, "distance_m": 10})
    assert m.target_lap == 2


def test_schema_covers_phase1_templates() -> None:
    assert set(TEMPLATE_PARAMS) == {
        "coach.brake_early",
        "coach.brake_late",
        "coach.min_speed_low",
        "coach.throttle_late",
        "coach.time_loss",
    }
