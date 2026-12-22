import numpy as np
import pytest

from impact_speed import get_impact_speed
from stopping_distance import get_stopping_distance


def test_far_obstacle_means_no_impact():
    assert get_impact_speed(100, 1000, 0.3) == 0


def test_obstacle_at_bumper_hits_at_full_speed():
    assert get_impact_speed(100, 0, 0.3) == pytest.approx(100)


def test_obstacle_inside_reaction_distance_hits_at_full_speed():
    assert get_impact_speed(100, 5, 0.3) == pytest.approx(100)


def test_zero_delay_stops_exactly_at_its_stopping_distance():
    distance_m = get_stopping_distance(100, 0)
    assert get_impact_speed(100, distance_m, 0) == pytest.approx(0, abs=1e-6)


def test_300ms_delay_turns_a_clean_stop_into_a_39kmph_impact():
    distance_m = get_stopping_distance(100, 0)
    assert get_impact_speed(100, distance_m, 0.3) == pytest.approx(38.9, abs=0.1)


def test_accepts_speed_arrays():
    speeds_kmph = np.array([0, 50, 100])
    distances_m = get_stopping_distance(speeds_kmph, 0)
    result = get_impact_speed(speeds_kmph, distances_m, 0.1)
    assert result.shape == (3,)
    assert result[0] == 0
