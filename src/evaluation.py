
import numpy as np

from .simulator import run_simulation


def run_experiments(
    algorithms,
    probabilities,
    num_rounds,
    epsilon,
    num_experiments,
    base_seed=1
):

    if num_experiments < 2:
        raise ValueError("Use at least 2 experiments.")

    all_results = {}

    seeds = range(
        base_seed,
        base_seed + num_experiments
    )

    for name, algorithm in algorithms.items():

        experiment_results = []

        for seed in seeds:

            results = run_simulation(
                algorithm,
                probabilities,
                num_rounds,
                epsilon,
                seed
            )

            experiment_results.append(results)

        # Extract results from all experiments
        clicks = [
            result["total_clicks"]
            for result in experiment_results
        ]

        ctrs = np.array([
            result["overall_ctr"] * 100
            for result in experiment_results
        ])

        reward_runs = np.array([
            result["cumulative_rewards"]
            for result in experiment_results
        ])

        regret_runs = np.array([
            result["cumulative_regret"]
            for result in experiment_results
        ])

        # Aggregate advertisement selections and rewards
        total_selections = np.sum(
            [r["ad_selections"] for r in experiment_results],
            axis=0
        )

        total_rewards = np.sum(
            [r["ad_rewards"] for r in experiment_results],
            axis=0
        )

        estimated_ctr = np.divide(
            total_rewards,
            total_selections,
            out=np.zeros(len(probabilities), dtype=float),
            where=total_selections != 0
        )

        # Performance statistics
        average_clicks = np.mean(clicks)
        average_ctr = np.mean(ctrs)

        ctr_std = np.std(ctrs, ddof=1)

        standard_error = ctr_std / np.sqrt(num_experiments)

        margin_of_error = 1.96 * standard_error

        # CTR estimation error
        mse = np.mean(
            (probabilities - estimated_ctr) ** 2
        )

        all_results[name] = {
            "runs": experiment_results,
            "average_clicks": average_clicks,
            "average_ctr": average_ctr,
            "ctr_std": ctr_std,
            "ci_lower": average_ctr - margin_of_error,
            "ci_upper": average_ctr + margin_of_error,
            "average_rewards": np.mean(reward_runs, axis=0),
            "average_regrets": np.mean(regret_runs, axis=0),
            "average_selections": total_selections / num_experiments,
            "estimated_ctr": estimated_ctr,
            "mse": mse
        }

    return all_results


def run_epsilon_experiments(
    epsilon_values,
    epsilon_algorithm,
    probabilities,
    num_rounds,
    num_experiments
):

    epsilon_results = {}

    for epsilon_value in epsilon_values:

        experiment_ctrs = []

        for seed in range(1, num_experiments + 1):

            results = run_simulation(
                epsilon_algorithm,
                probabilities,
                num_rounds,
                epsilon_value,
                seed
            )

            experiment_ctrs.append(
                results["overall_ctr"] * 100
            )

        epsilon_results[epsilon_value] = np.mean(
            experiment_ctrs
        )

    return epsilon_results
