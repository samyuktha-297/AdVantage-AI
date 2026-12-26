
import numpy as np
import matplotlib.pyplot as plt

from src.environment import AD_PROBABILITIES

from src.algorithms import (
    select_random_ad,
    select_epsilon_greedy_ad,
    select_ucb_ad
)

from src.evaluation import (
    run_experiments,
    run_epsilon_experiments
)


# ==========================================
# 1. EXPERIMENT CONFIGURATION
# ==========================================

NUM_ROUNDS = 1000
EPSILON = 0.1
NUM_EXPERIMENTS = 100

algorithms = {
    "Random": select_random_ad,
    "Epsilon-Greedy": select_epsilon_greedy_ad,
    "UCB": select_ucb_ad
}


# ==========================================
# 2. RUN ALGORITHM EXPERIMENTS
# ==========================================

all_results = run_experiments(
    algorithms,
    AD_PROBABILITIES,
    NUM_ROUNDS,
    EPSILON,
    NUM_EXPERIMENTS
)


# ==========================================
# 3. DISPLAY PERFORMANCE COMPARISON
# ==========================================

print("\n--- MULTI-EXPERIMENT COMPARISON ---")

print("Experiments:", NUM_EXPERIMENTS)
print("Rounds per experiment:", NUM_ROUNDS)

for name, result in all_results.items():

    print("\nAlgorithm:", name)

    print("Average Clicks:", round(result["average_clicks"], 2))

    print("Average CTR:", round(result["average_ctr"], 2), "%")

    print("CTR Standard Deviation:", round(result["ctr_std"], 2))

    print(
        "95% Approximate Confidence Interval:",
        round(result["ci_lower"], 2),
        "% to",
        round(result["ci_upper"], 2),
        "%"
    )

    print("CTR Estimation MSE:", round(result["mse"], 6))


# ==========================================
# 4. CUMULATIVE REWARD GRAPH
# ==========================================

plt.figure(figsize=(10, 5))

for name, result in all_results.items():

    plt.plot(
        result["average_rewards"],
        label=name
    )

plt.title("Average Cumulative Reward")
plt.xlabel("Rounds")
plt.ylabel("Average Cumulative Clicks")
plt.legend()
plt.grid(True)
plt.tight_layout()


# ==========================================
# 5. CUMULATIVE REGRET GRAPH
# ==========================================

plt.figure(figsize=(10, 5))

for name, result in all_results.items():

    plt.plot(
        result["average_regrets"],
        label=name
    )

plt.title("Average Cumulative Regret")
plt.xlabel("Rounds")
plt.ylabel("Average Expected Regret")
plt.legend()
plt.grid(True)
plt.tight_layout()


# ==========================================
# 6. ADVERTISEMENT SELECTION GRAPH
# ==========================================

ad_ids = np.arange(len(AD_PROBABILITIES))

bar_width = 0.25

plt.figure(figsize=(10, 5))

for index, (name, result) in enumerate(all_results.items()):

    plt.bar(
        ad_ids + index * bar_width,
        result["average_selections"],
        bar_width,
        label=name
    )

plt.title("Advertisement Selection Comparison")
plt.xlabel("Advertisement")
plt.ylabel("Average Selections")
plt.xticks(
    ad_ids + bar_width,
    [f"Ad {i}" for i in ad_ids]
)
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()


# ==========================================
# 7. ACTUAL CTR VS ESTIMATED CTR
# ==========================================

plt.figure(figsize=(11, 5))

bar_width = 0.2

plt.bar(
    ad_ids - 1.5 * bar_width,
    AD_PROBABILITIES * 100,
    bar_width,
    label="Actual CTR"
)

for index, (name, result) in enumerate(all_results.items()):

    plt.bar(
        ad_ids + (index - 0.5) * bar_width,
        result["estimated_ctr"] * 100,
        bar_width,
        label=name
    )

plt.title("Actual CTR vs Estimated CTR")
plt.xlabel("Advertisement")
plt.ylabel("CTR (%)")
plt.xticks(ad_ids, [f"Ad {i}" for i in ad_ids])
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()


# ==========================================
# 8. MSE COMPARISON
# ==========================================

plt.figure(figsize=(8, 5))

plt.bar(
    list(all_results.keys()),
    [result["mse"] for result in all_results.values()]
)

plt.title("CTR Estimation Error - MSE")
plt.xlabel("Algorithm")
plt.ylabel("Mean Squared Error")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()


# ==========================================
# 9. EPSILON PARAMETER EXPERIMENT
# ==========================================

epsilon_values = [0.01, 0.05, 0.1, 0.2, 0.3, 0.5]

epsilon_results = run_epsilon_experiments(
    epsilon_values,
    select_epsilon_greedy_ad,
    AD_PROBABILITIES,
    NUM_ROUNDS,
    NUM_EXPERIMENTS
)

print("\n--- EPSILON PARAMETER EXPERIMENT ---")

for epsilon_value, average_ctr in epsilon_results.items():

    print(
        "Epsilon:", epsilon_value,
        "| Average CTR:", round(average_ctr, 2), "%"
    )


plt.figure(figsize=(9, 5))

plt.plot(
    list(epsilon_results.keys()),
    list(epsilon_results.values()),
    marker="o"
)

plt.title("Effect of Epsilon on Epsilon-Greedy")
plt.xlabel("Epsilon")
plt.ylabel("Average CTR (%)")
plt.grid(True)
plt.tight_layout()


# ==========================================
# 10. CONFIDENCE INTERVAL GRAPH
# ==========================================

names = list(all_results.keys())

averages = [
    all_results[name]["average_ctr"]
    for name in names
]

lower_errors = [
    all_results[name]["average_ctr"]
    - all_results[name]["ci_lower"]
    for name in names
]

upper_errors = [
    all_results[name]["ci_upper"]
    - all_results[name]["average_ctr"]
    for name in names
]

plt.figure(figsize=(9, 5))

plt.errorbar(
    names,
    averages,
    yerr=[lower_errors, upper_errors],
    fmt="o",
    capsize=8
)

plt.title("Algorithm CTR with Approximate 95% Confidence Intervals")
plt.xlabel("Algorithm")
plt.ylabel("Average CTR (%)")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()


# ==========================================
# 11. DISPLAY ALL GRAPHS
# ==========================================

print("\nML ENGINE EXECUTION COMPLETED SUCCESSFULLY!")

plt.show()
