from pathlib import Path
from typing import Any

import pytest

from pitbuddy.telemetry.frame import Frame
from pitbuddy.telemetry.npz import NpzSource, write_npz
from tests.synthetic import synthetic_lap, synthetic_session, synthetic_session_frames


def test_npz_roundtrip(tmp_path: Path) -> None:
    frames = synthetic_session_frames([{}, {}])
    write_npz(tmp_path / "s.npz", synthetic_session(), frames)
    src = NpzSource(tmp_path / "s.npz")
    assert src.session == synthetic_session()
    assert list(src.frames()) == frames
    assert src.realtime is False


def test_npz_roundtrip_keeps_optional_none(tmp_path: Path) -> None:
    frames = synthetic_session_frames([{}])
    assert frames[0].car_left_right is None
    write_npz(tmp_path / "s.npz", synthetic_session(), frames)
    assert all(f.car_left_right is None for f in NpzSource(tmp_path / "s.npz").frames())


def test_npz_roundtrip_mixed_optional(tmp_path: Path) -> None:
    from dataclasses import replace

    frames = synthetic_session_frames([{}])
    frames[0] = replace(frames[0], incidents=None)
    write_npz(tmp_path / "s.npz", synthetic_session(), frames)
    back = list(NpzSource(tmp_path / "s.npz").frames())
    assert back[0].incidents is None and back[1].incidents == 0
    assert back == frames


def test_npz_keeps_exact_path(tmp_path: Path) -> None:
    frames = synthetic_session_frames([{}])
    write_npz(tmp_path / "s.tmp", synthetic_session(), frames)
    assert (tmp_path / "s.tmp").exists() and not (tmp_path / "s.tmp.npz").exists()
    assert list(NpzSource(tmp_path / "s.tmp").frames()) == frames


def test_synthetic_lap_shape() -> None:
    lap = synthetic_lap(1, 0.0)
    assert all(f.lap == 1 for f in lap)
    assert lap[0].lap_dist_pct < 0.01 and lap[-1].lap_dist_pct > 0.99
    times = [f.session_time for f in lap]
    assert all(b - a == pytest.approx(1 / 60) for a, b in zip(times, times[1:], strict=False))
    assert max(f.speed for f in lap) == pytest.approx(250 / 3.6, rel=0.01)


def test_synthetic_brake_shift_costs_time() -> None:
    base = synthetic_lap(1, 0.0)
    early = synthetic_lap(1, 0.0, brake_shift_m={1: -12})
    assert early[-1].session_time - base[-1].session_time > 0.05


def test_synthetic_min_speed_delta() -> None:
    base = synthetic_lap(1, 0.0)
    slow = synthetic_lap(1, 0.0, min_speed_delta_kmh={3: -5})

    def min_kmh(frames: list, lo: float, hi: float) -> float:  # type: ignore[type-arg]
        return min(f.speed for f in frames if lo <= f.lap_dist_pct <= hi) * 3.6

    assert min_kmh(slow, 0.80, 0.88) == pytest.approx(min_kmh(base, 0.80, 0.88) - 5, abs=0.5)


def test_synthetic_session_laps_continue() -> None:
    frames = synthetic_session_frames([{}, {"off_track": True}, {"pit": True}])
    assert [f.lap for f in frames][0] == 1 and frames[-1].lap == 3
    assert any(f.track_surface == 0 for f in frames if f.lap == 2)
    assert any(f.on_pit_road for f in frames if f.lap == 3)
    times = [f.session_time for f in frames]
    assert times == sorted(times)


def test_synthetic_exit_speed_restored_after_slow_apex() -> None:
    slow = synthetic_lap(1, 0.0, min_speed_delta_kmh={3: -5})
    after = [f for f in slow if f.lap_dist > 0.88 * 3000 + 2]
    assert after[0].speed == pytest.approx(250 / 3.6, rel=0.001)


def test_npz_rejects_non_increasing_time(tmp_path: Path) -> None:
    from dataclasses import replace

    frames = synthetic_session_frames([{}])
    frames[5] = replace(frames[5], session_time=frames[4].session_time)
    write_npz(tmp_path / "s.npz", synthetic_session(), frames)
    with pytest.raises(ValueError, match="session_time"):
        NpzSource(tmp_path / "s.npz")


def test_session_continuous_across_sf_corner() -> None:
    # 0.985에서 시작한 코너는 1랩에 속한다.
    # 2랩의 설정이 2랩 첫 부분(그 코너의 뒷부분)을 바꾸면 안 된다.
    from tests.synthetic import SyntheticCorner

    corner = [SyntheticCorner(0.985, 0.06, 90)]
    plain = synthetic_session_frames([{"corners": corner}, {"corners": corner}])
    slow2 = synthetic_session_frames(
        [{"corners": corner}, {"corners": corner, "min_speed_delta_kmh": {1: -10}}]
    )

    def head(frames: list) -> list[float]:  # type: ignore[type-arg]
        return [f.speed for f in frames if f.lap == 2 and f.lap_dist_pct < 0.06]

    assert head(slow2) == pytest.approx(head(plain))


@pytest.mark.parametrize("bad", [float("inf"), float("nan")])
def test_npz_rejects_non_finite_time(tmp_path: Path, bad: float) -> None:
    from dataclasses import replace

    frames = synthetic_session_frames([{}])
    frames[-1] = replace(frames[-1], session_time=bad)
    write_npz(tmp_path / "s.npz", synthetic_session(), frames)
    with pytest.raises(ValueError, match="session_time"):
        NpzSource(tmp_path / "s.npz")


def test_npz_rejects_decreasing_unsigned_time(tmp_path: Path) -> None:
    import json
    from dataclasses import asdict

    import numpy as np

    meta = {"version": 1, "session": asdict(synthetic_session())}
    cols = {
        name: np.zeros(2)
        for name in (
            "lap_dist",
            "lap_dist_pct",
            "speed",
            "throttle",
            "brake",
            "steering",
            "fuel_level",
        )
    }
    with (tmp_path / "s.npz").open("wb") as fh:
        np.savez_compressed(
            fh,
            allow_pickle=False,
            __meta__=np.asarray(json.dumps(meta)),
            session_time=np.asarray([2, 1], dtype=np.uint64),
            lap=np.ones(2, dtype=np.int64),
            gear=np.ones(2, dtype=np.int64),
            on_pit_road=np.zeros(2, dtype=bool),
            **cols,
        )
    with pytest.raises(ValueError, match="session_time"):
        NpzSource(tmp_path / "s.npz")


def test_npz_rejects_misaligned_columns(tmp_path: Path) -> None:
    import numpy as np

    write_npz(tmp_path / "s.npz", synthetic_session(), synthetic_session_frames([{}]))
    with np.load(tmp_path / "s.npz") as data:
        arrays = {k: data[k] for k in data.files}
    arrays["speed"] = np.zeros(3)
    with (tmp_path / "bad.npz").open("wb") as fh:
        np.savez_compressed(fh, allow_pickle=False, **arrays)
    with pytest.raises(ValueError, match="speed"):
        NpzSource(tmp_path / "bad.npz")


def _rewrite(tmp_path: Path, change: dict[str, object], drop: tuple[str, ...] = ()) -> Path:
    import numpy as np

    write_npz(tmp_path / "s.npz", synthetic_session(), synthetic_session_frames([{}]))
    with np.load(tmp_path / "s.npz") as data:
        arrays = {k: data[k] for k in data.files if k not in drop}
    arrays.update(change)  # type: ignore[arg-type]
    out = tmp_path / "x.npz"
    with out.open("wb") as fh:
        np.savez_compressed(fh, allow_pickle=False, **arrays)  # type: ignore[arg-type]
    return out


def test_npz_rejects_missing_required(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="speed"):
        NpzSource(_rewrite(tmp_path, {}, drop=("speed",)))


def test_npz_ignores_unknown_arrays(tmp_path: Path) -> None:
    import numpy as np

    path = _rewrite(tmp_path, {"car_idx_lap_dist_pct": np.zeros((10, 64))})
    assert len(list(NpzSource(path).frames())) > 0


def test_npz_ignores_mask_on_required(tmp_path: Path) -> None:
    import numpy as np

    path = _rewrite(tmp_path, {"__mask__session_time": np.zeros(1, dtype=bool)})
    assert all(f.session_time is not None for f in NpzSource(path).frames())


def test_synthetic_session_ticks_unique_and_roundtrip(tmp_path: Path) -> None:
    # 랩마다 랩타임이 달라도 세션 시간축의 각 틱은 한 번만 나온다(NpzSource는 중복 시각을 거부).
    shifts = [0.0, -12.0, -7.3, 4.1, -0.01, -3.333, 9.9, -12.0, 0.0, -5.5, 2.2, -1.0]
    frames = synthetic_session_frames([{"brake_shift_m": {1: s, 3: -s / 2}} for s in shifts])
    times = [f.session_time for f in frames]
    assert all(b > a for a, b in zip(times, times[1:], strict=False))
    write_npz(tmp_path / "s.npz", synthetic_session(), frames)
    assert list(NpzSource(tmp_path / "s.npz").frames()) == frames


def test_synthetic_lap_boundary_just_after_tick(monkeypatch: pytest.MonkeyPatch) -> None:
    # 랩 경계(출발선 통과 시각)가 직전 랩의 마지막 틱 바로 뒤(1e-12초)여도 그 틱을 다시 내지 않는다.
    import tests.synthetic as synthetic

    real = synthetic._lap_frames  # pyright: ignore[reportPrivateUsage]

    def boundary_after_last_tick(
        lap: int, t0: float, first_tick: int | None, **kw: Any
    ) -> tuple[list[Frame], float, int]:
        frames, _, next_tick = real(lap, t0, first_tick, **kw)
        return frames, (next_tick - 1) * synthetic.DT + 1e-12 - t0, next_tick

    monkeypatch.setattr(synthetic, "_lap_frames", boundary_after_last_tick)
    times = [f.session_time for f in synthetic.synthetic_session_frames([{}, {}, {}])]
    assert all(b > a for a, b in zip(times, times[1:], strict=False))
