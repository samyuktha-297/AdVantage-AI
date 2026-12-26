
import numpy as np


# =====================================
# 1. RANDOM SELECTION
# =====================================

def select_random_ad(ad_selections, ad_rewards, epsilon, rng):

    return rng.integers(0, len(ad_selections))


# =====================================
# 2. EPSILON-GREEDY
# =====================================

def select_epsilon_greedy_ad(
    ad_selections,
    ad_rewards,
    epsilon,
    rng
):

    unselected_ads = np.where(ad_selections == 0)[0]

    if len(unselected_ads) > 0:
        return rng.choice(unselected_ads)

    elif rng.random() < epsilon:
        return rng.integers(0, len(ad_selections))

    else:
        estimated_ctr = ad_rewards / ad_selections

        best_ads = np.where(
            estimated_ctr == np.max(estimated_ctr)
        )[0]

        return rng.choice(best_ads)


# =====================================
# 3. UPPER CONFIDENCE BOUND (UCB)
# =====================================

def select_ucb_ad(ad_selections, ad_rewards, epsilon, rng):

    unselected_ads = np.where(ad_selections == 0)[0]

    if len(unselected_ads) > 0:
        return rng.choice(unselected_ads)

    current_round = np.sum(ad_selections) + 1

    estimated_ctr = ad_rewards / ad_selections

    exploration_bonus = np.sqrt(
        (2 * np.log(current_round)) / ad_selections
    )

    ucb_scores = estimated_ctr + exploration_bonus

    best_ads = np.where(
        ucb_scores == np.max(ucb_scores)
    )[0]

    return rng.choice(best_ads)
