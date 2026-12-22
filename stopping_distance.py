def get_stopping_distance(
    speed_kmph: float, delay_s: float, decel_mps2: float = 7.0
) -> float:
    speed_mps = speed_kmph / 3.6
    reaction_distance = speed_mps * delay_s
    braking_distance = speed_mps**2 / (2 * decel_mps2)
    return reaction_distance + braking_distance
