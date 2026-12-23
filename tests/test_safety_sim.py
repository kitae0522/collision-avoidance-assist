import numpy as np

from safety_sim import Perception, simulate_impacts


def perfect_perception(latency_s: float) -> Perception:
    return Perception(
        name="perfect",
        true_distances_m=np.linspace(1, 80, 100),
        relative_errors=np.zeros(100),
        latencies_s=np.full(100, latency_s),
    )


def test_perfect_perception_never_hits_a_far_stopped_car():
    rng = np.random.default_rng(0)
    impacts = simulate_impacts(perfect_perception(0.1), 100, 300, 1000, rng)
    assert (impacts == 0).all()


def test_cut_in_inside_braking_distance_always_hits():
    rng = np.random.default_rng(0)
    impacts = simulate_impacts(perfect_perception(0.1), 50, 5, 1000, rng)
    assert (impacts > 0).all()


def test_slower_perception_needs_more_room_after_a_cut_in():
    rng = np.random.default_rng(0)
    fast = simulate_impacts(perfect_perception(0.1), 50, 20, 1000, rng)
    slow = simulate_impacts(perfect_perception(1.0), 50, 20, 1000, rng)
    assert (fast == 0).all()
    assert (slow > 0).all()


def test_missed_detections_delay_braking():
    rng = np.random.default_rng(0)
    errors = np.zeros(100)
    errors[::2] = np.nan  # the detector misses every other car
    half_missed = Perception(
        "half missed", np.linspace(1, 80, 100), errors, np.full(100, 0.1)
    )
    always_seen = simulate_impacts(perfect_perception(0.1), 50, 20, 2000, rng)
    sometimes_missed = simulate_impacts(half_missed, 50, 20, 2000, rng)
    assert (always_seen == 0).all()
    assert (sometimes_missed > 0).mean() > 0.3
