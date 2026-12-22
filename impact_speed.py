import numpy as np


def get_impact_speed(
    speed_kmph: float | np.ndarray,
    obstacle_distance_m: float | np.ndarray,
    delay_s: float,
    decel_mps2: float = 7.0,
) -> float | np.ndarray:
    speed_mps = np.asarray(speed_kmph, dtype=float) / 3.6
    reaction_distance_m = speed_mps * delay_s
    braking_room_m = np.maximum(obstacle_distance_m - reaction_distance_m, 0)
    impact_speed_sq = speed_mps**2 - 2 * decel_mps2 * braking_room_m
    impact_speed_mps = np.sqrt(np.maximum(impact_speed_sq, 0))
    return impact_speed_mps * 3.6
