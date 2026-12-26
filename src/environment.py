
import numpy as np

# True click probabilities for five advertisements
AD_PROBABILITIES = np.array([
    0.025,
    0.040,
    0.065,
    0.080,
    0.055
])


def generate_reward(selected_ad, probabilities, rng):
    """Generate a click (1) or no click (0)."""

    return int(
        rng.binomial(1, probabilities[selected_ad])
    )
