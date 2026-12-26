
import numpy as np

from src.environment import AD_PROBABILITIES

from src.algorithms import (
    select_random_ad,
    select_epsilon_greedy_ad,
    select_ucb_ad
)

from src.simulator import run_simulation


algorithms = {
    "Random": select_random_ad,
    "Epsilon-Greedy": select_epsilon_greedy_ad,
    "UCB": select_ucb_ad
}

NUM_ROUNDS = 1000
EPSILON = 0.1
SEED = 42


print("\n--- ML ENGINE VALIDATION ---")


for name, algorithm in algorithms.items():

    print(f"\nTesting {name}...")

    results = run_simulation(
        algorithm,
        AD_PROBABILITIES,
        NUM_ROUNDS,
        EPSILON,
        SEED
    )

    # Check 1: Exactly 1000 selections
    assert np.sum(results["ad_selections"]) == NUM_ROUNDS

    # Check 2: Rewards cannot exceed selections
    assert np.all(
        results["ad_rewards"] <= results["ad_selections"]
    )

    # Check 3: Every reward is non-negative
    assert np.all(results["ad_rewards"] >= 0)

    # Check 4: Cumulative reward length
    assert len(results["cumulative_rewards"]) == NUM_ROUNDS

    # Check 5: Cumulative regret length
    assert len(results["cumulative_regret"]) == NUM_ROUNDS

    # Check 6: Total clicks match advertisement rewards
    assert results["total_clicks"] == np.sum(results["ad_rewards"])

    # Check 7: Final cumulative reward matches total clicks
    assert results["cumulative_rewards"][-1] == results["total_clicks"]

    # Check 8: Regret never decreases
    assert np.all(np.diff(results["cumulative_regret"]) >= 0)

    print(f"{name}: All checks passed!")


print("\nALL ALGORITHMS PASSED VALIDATION!")

# ==========================================
# REPRODUCIBILITY TEST
# ==========================================

print("\n--- REPRODUCIBILITY TEST ---")

first_run = run_simulation(
    select_epsilon_greedy_ad,
    AD_PROBABILITIES,
    NUM_ROUNDS,
    EPSILON,
    SEED
)

second_run = run_simulation(
    select_epsilon_greedy_ad,
    AD_PROBABILITIES,
    NUM_ROUNDS,
    EPSILON,
    SEED
)

assert first_run["total_clicks"] == second_run["total_clicks"]

assert np.array_equal(
    first_run["ad_selections"],
    second_run["ad_selections"]
)

assert np.array_equal(
    first_run["ad_rewards"],
    second_run["ad_rewards"]
)

print("First run clicks:", first_run["total_clicks"])
print("Second run clicks:", second_run["total_clicks"])

print("Reproducibility test passed!")

# ==========================================
# BEST ADVERTISEMENT AND REGRET VALIDATION
# ==========================================

print("\n--- BEST ADVERTISEMENT TEST ---")

best_ad = np.argmax(AD_PROBABILITIES)

print("Best Advertisement: Ad", best_ad)
print("Best Advertisement CTR:", AD_PROBABILITIES[best_ad] * 100, "%")

assert best_ad == 3

print("Best advertisement test passed!")


# ==========================================
# REGRET VALIDATION
# ==========================================

print("\n--- REGRET VALIDATION ---")

results = run_simulation(
    select_ucb_ad,
    AD_PROBABILITIES,
    NUM_ROUNDS,
    EPSILON,
    SEED
)

expected_regret = np.sum(
    (np.max(AD_PROBABILITIES) - AD_PROBABILITIES)
    * results["ad_selections"]
)

actual_regret = results["cumulative_regret"][-1]

print("Calculated Regret:", round(actual_regret, 4))
print("Expected Regret:", round(expected_regret, 4))

assert np.isclose(actual_regret, expected_regret)

print("Regret validation passed!")


# ==========================================
# INVALID INPUT TEST
# ==========================================

print("\n--- INVALID INPUT TEST ---")

try:

    run_simulation(
        select_random_ad,
        AD_PROBABILITIES,
        0,
        EPSILON,
        SEED
    )

except ValueError:

    print("Zero-round input correctly rejected!")

else:

    raise AssertionError("Invalid input was not rejected.")


print("\nALL ADDITIONAL VALIDATION TESTS PASSED!")

# ==========================================
# INPUT VALIDATION TESTS
# ==========================================

print("\n--- INPUT VALIDATION TESTS ---")

invalid_inputs = [
    ("Negative epsilon", AD_PROBABILITIES, -0.1),
    ("Epsilon above 1", AD_PROBABILITIES, 1.1),
    ("Negative probability", np.array([0.5, -0.1]), 0.1),
    ("Probability above 1", np.array([0.5, 1.2]), 0.1),
    ("Empty probabilities", np.array([]), 0.1),
    ("NaN probability", np.array([0.5, np.nan]), 0.1)
]

for test_name, probabilities, epsilon in invalid_inputs:

    try:
        run_simulation(
            select_random_ad,
            probabilities,
            10,
            epsilon,
            SEED
        )

    except ValueError:
        print(test_name, "- Correctly rejected!")

    else:
        raise AssertionError(
            f"{test_name} was not rejected."
        )

print("\nALL INPUT VALIDATION TESTS PASSED!")
