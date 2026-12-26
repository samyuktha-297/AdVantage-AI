
import numpy as np

from .environment import generate_reward


def run_simulation(
    algorithm,
    probabilities,
    num_rounds,
    epsilon,
    seed
):

    # Validate inputs
    if not isinstance(num_rounds, int) or isinstance(num_rounds, bool) or num_rounds <= 0:
        raise ValueError("Number of rounds must be a positive integer.")

    if not 0 <= epsilon <= 1:
        raise ValueError("Epsilon must be between 0 and 1.")

    probabilities = np.asarray(probabilities, dtype=float)

    if probabilities.ndim != 1 or len(probabilities) == 0:
        raise ValueError("At least one advertisement is required.")

    if not np.all(np.isfinite(probabilities)):
        raise ValueError("Probabilities must be finite numbers.")

    if np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("Probabilities must be between 0 and 1.")

    rng = np.random.default_rng(seed)

    num_ads = len(probabilities)

    ad_selections = np.zeros(num_ads, dtype=int)
    ad_rewards = np.zeros(num_ads, dtype=int)

    total_clicks = 0
    total_regret = 0

    cumulative_rewards = []
    cumulative_regret = []

    # New: store learning history
    selected_ads = []
    estimated_ctr_history = []
    selection_history = []

    best_probability = np.max(probabilities)

    for round_number in range(num_rounds):

        selected_ad = algorithm(
            ad_selections,
            ad_rewards,
            epsilon,
            rng
        )

        reward = generate_reward(
            selected_ad,
            probabilities,
            rng
        )

        total_regret += (
            best_probability - probabilities[selected_ad]
        )

        ad_selections[selected_ad] += 1
        ad_rewards[selected_ad] += reward
        total_clicks += reward

        cumulative_rewards.append(total_clicks)
        cumulative_regret.append(total_regret)

        # Record which advertisement was selected
        selected_ads.append(selected_ad)

        # Record estimated CTR for every advertisement
        estimated_ctr = np.divide(
            ad_rewards,
            ad_selections,
            out=np.zeros(num_ads, dtype=float),
            where=ad_selections != 0
        )

        estimated_ctr_history.append(estimated_ctr.copy())

        # Record cumulative selections
        selection_history.append(ad_selections.copy())

    return {
        "total_clicks": total_clicks,
        "overall_ctr": total_clicks / num_rounds,
        "ad_selections": ad_selections,
        "ad_rewards": ad_rewards,
        "cumulative_rewards": cumulative_rewards,
        "cumulative_regret": cumulative_regret,

        # New learning-history outputs
        "selected_ads": selected_ads,
        "estimated_ctr_history": np.array(estimated_ctr_history),
        "selection_history": np.array(selection_history)
    }
