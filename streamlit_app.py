
import streamlit as st
import pandas as pd
import plotly.express as px
import time

from src.environment import AD_PROBABILITIES
from src.algorithms import (
    select_random_ad,
    select_epsilon_greedy_ad,
    select_ucb_ad
)
from src.simulator import run_simulation


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AdVantage AI",
    page_icon="📊",
    layout="wide"
)


# --------------------------------------------------
# ALGORITHM DETAILS
# --------------------------------------------------

ALGORITHMS = {
    "Random": select_random_ad,
    "Epsilon-Greedy": select_epsilon_greedy_ad,
    "UCB": select_ucb_ad
}


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("📊 AdVantage AI")
st.subheader("Intelligent Advertisement Selection & Optimization")

st.write(
    "An interactive Multi-Armed Bandit platform "
    "that simulates advertisement selection and "
    "compares algorithm performance."
)

st.divider()


# --------------------------------------------------
# SIDEBAR SETTINGS
# --------------------------------------------------

st.sidebar.header("⚙️ Experiment Settings")

selected_algorithm = st.sidebar.selectbox(
    "Choose Algorithm",
    list(ALGORITHMS.keys())
)

num_rounds = st.sidebar.slider(
    "Number of Rounds",
    min_value=100,
    max_value=5000,
    value=1000,
    step=100
)

epsilon = st.sidebar.slider(
    "Exploration Rate (Epsilon)",
    min_value=0.01,
    max_value=1.0,
    value=0.1,
    step=0.01
)

run_button = st.sidebar.button(
    "🚀 Run Simulation",
    use_container_width=True
)


# --------------------------------------------------
# ADVERTISEMENT INFORMATION
# --------------------------------------------------

st.header("Advertisement Environment")

ad_data = pd.DataFrame({
    "Advertisement": [
        f"Ad {i}" for i in range(len(AD_PROBABILITIES))
    ],
    "True CTR (%)": AD_PROBABILITIES * 100
})

st.dataframe(
    ad_data,
    use_container_width=True,
    hide_index=True
)

st.caption(
    "True CTR represents the simulated probability of a click "
    "for each advertisement. The learning algorithms do not "
    "receive this information directly."
)

st.divider()


# --------------------------------------------------
# SIMULATION
# --------------------------------------------------

if run_button:

    with st.spinner("Running advertisement simulation..."):

        results = run_simulation(
            algorithm=ALGORITHMS[selected_algorithm],
            probabilities=AD_PROBABILITIES,
            num_rounds=num_rounds,
            epsilon=epsilon,
            seed=42
        )

    st.session_state["simulation_results"] = results
    st.session_state["selected_algorithm"] = selected_algorithm
    st.session_state["num_rounds"] = num_rounds

if "simulation_results" in st.session_state:

    results = st.session_state["simulation_results"]

    algorithm_name = st.session_state["selected_algorithm"]
    rounds = st.session_state["num_rounds"]

    st.header("Simulation Results")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Clicks",
        results["total_clicks"]
    )

    col2.metric(
        "Click-Through Rate",
        f'{results["overall_ctr"] * 100:.2f}%'
    )

    col3.metric(
        "Total Rounds",
        rounds
    )

    col4.metric(
        "Algorithm",
        algorithm_name
    )

    st.divider()

    # ----------------------------------------------
    # CUMULATIVE REWARD CHART
    # ----------------------------------------------

    st.subheader("📈 Learning Progress – Cumulative Clicks")

    reward_df = pd.DataFrame({
        "Round": range(1, rounds + 1),
        "Cumulative Clicks": results["cumulative_rewards"]
    })

    reward_chart = px.line(
        reward_df,
        x="Round",
        y="Cumulative Clicks",
        title="How Clicks Accumulate Over Time"
    )

    st.plotly_chart(
        reward_chart,
        use_container_width=True
    )

    # ----------------------------------------------
    # CUMULATIVE REGRET CHART
    # ----------------------------------------------

    st.subheader("📉 Cumulative Regret")

    regret_df = pd.DataFrame({
        "Round": range(1, rounds + 1),
        "Cumulative Regret": results["cumulative_regret"]
    })

    regret_chart = px.line(
        regret_df,
        x="Round",
        y="Cumulative Regret",
        title="Opportunity Lost Compared with the Best Advertisement"
    )

    st.plotly_chart(
        regret_chart,
        use_container_width=True
    )

    # ----------------------------------------------
    # ADVERTISEMENT SELECTION CHART
    # ----------------------------------------------

    st.subheader("🎯 Advertisement Selection Distribution")

    selection_df = pd.DataFrame({
        "Advertisement": [
            f"Ad {i}" for i in range(len(results["ad_selections"]))
        ],
        "Selections": results["ad_selections"]
    })

    selection_chart = px.bar(
        selection_df,
        x="Advertisement",
        y="Selections",
        color="Advertisement",
        title="How Frequently Each Advertisement Was Selected"
    )

    st.plotly_chart(
        selection_chart,
        use_container_width=True
    )

    # ----------------------------------------------
    # SMART SUMMARY
    # ----------------------------------------------

    st.subheader("💡 Simulation Summary")

    best_selected_ad = int(
        results["ad_selections"].argmax()
    )

    st.write(
        f"The **{algorithm_name}** algorithm completed "
        f"{rounds} advertisement-selection rounds."
    )

    st.write(
        f"It generated **{results['total_clicks']} clicks**, "
        f"with an overall CTR of "
        f"**{results['overall_ctr'] * 100:.2f}%**."
    )

    st.write(
        f"Advertisement **Ad {best_selected_ad}** "
        f"was selected most frequently."
    )

    # ----------------------------------------------
    # DOWNLOAD REPORT
    # ----------------------------------------------

    report_df = pd.DataFrame({
        "Advertisement": [
            f"Ad {i}" for i in range(len(results["ad_selections"]))
        ],
        "Selections": results["ad_selections"],
        "Clicks": results["ad_rewards"],
        "Estimated CTR (%)": [
            (reward / selections * 100) if selections > 0 else 0
            for reward, selections in zip(
                results["ad_rewards"],
                results["ad_selections"]
            )
        ]
    })

    st.subheader("📥 Download Performance Report")

    st.download_button(
        label="Download CSV Report",
        data=report_df.to_csv(index=False),
        file_name="advantage_ai_performance_report.csv",
        mime="text/csv"
    )

else:

    st.info(
        "Choose your experiment settings in the sidebar "
        "and click Run Simulation to get started."
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "AdVantage AI | Multi-Armed Bandit Advertisement "
    "Optimization | Educational Simulation Project"
)

# ==================================================
# ALGORITHM ARENA
# ==================================================

from src.evaluation import run_experiments

st.divider()

st.title("🏆 Algorithm Arena")

st.write(
    "Watch three advertisement-selection algorithms "
    "compete across multiple experiments."
)

st.info(
    "Each algorithm gets the same advertisement environment "
    "and experiment settings. Rewards are independently "
    "generated during each simulation."
)

if st.button("⚔️ Start Algorithm Battle", width="stretch"):

    with st.spinner("Running 50 experiments for each algorithm..."):

        arena_results = run_experiments(
            algorithms=ALGORITHMS,
            probabilities=AD_PROBABILITIES,
            num_rounds=num_rounds,
            epsilon=epsilon,
            num_experiments=50,
            base_seed=1
        )

        st.session_state["arena_results"] = arena_results

if "arena_results" in st.session_state:

    arena_results = st.session_state["arena_results"]

    st.subheader("📊 Competition Results")

    comparison_df = pd.DataFrame([
        {
            "Algorithm": name,
            "Average Clicks": round(data["average_clicks"], 2),
            "Average CTR (%)": round(data["average_ctr"], 2),
            "CTR Standard Deviation": round(data["ctr_std"], 2),
            "Average Regret": round(data["average_regrets"][-1], 2)
        }
        for name, data in arena_results.items()
    ])

    st.dataframe(
        comparison_df,
        use_container_width=True,
        hide_index=True
    )

    # CTR COMPARISON

    st.subheader("🥇 Average CTR Comparison")

    ctr_chart = px.bar(
        comparison_df,
        x="Algorithm",
        y="Average CTR (%)",
        color="Algorithm",
        title="Which Algorithm Generates More Clicks?"
    )

    st.plotly_chart(ctr_chart, width="stretch")

    # CUMULATIVE REWARD COMPARISON

    st.subheader("📈 Learning Performance")

    reward_data = []

    for name, data in arena_results.items():

        for round_number, reward in enumerate(
            data["average_rewards"], start=1
        ):

            reward_data.append({
                "Round": round_number,
                "Algorithm": name,
                "Average Cumulative Clicks": reward
            })

    reward_df = pd.DataFrame(reward_data)

    reward_chart = px.line(
        reward_df,
        x="Round",
        y="Average Cumulative Clicks",
        color="Algorithm",
        title="Average Cumulative Clicks Across Experiments"
    )

    st.plotly_chart(reward_chart, width="stretch")

    # REGRET COMPARISON

    st.subheader("📉 Learning Efficiency – Regret")

    regret_data = []

    for name, data in arena_results.items():

        for round_number, regret in enumerate(
            data["average_regrets"], start=1
        ):

            regret_data.append({
                "Round": round_number,
                "Algorithm": name,
                "Average Cumulative Regret": regret
            })

    regret_df = pd.DataFrame(regret_data)

    regret_chart = px.line(
        regret_df,
        x="Round",
        y="Average Cumulative Regret",
        color="Algorithm",
        title="Average Cumulative Regret Comparison"
    )

    st.plotly_chart(regret_chart, width="stretch")

    # WINNER

    winner = comparison_df.loc[
        comparison_df["Average CTR (%)"].idxmax()
    ]

    st.success(
        f"🏆 Best average CTR in this competition: "
        f"{winner['Algorithm']} "
        f"({winner['Average CTR (%)']:.2f}%)"
    )

    # DOWNLOAD

    st.subheader("📥 Download Arena Results")

    st.download_button(
        label="Download Algorithm Comparison CSV",
        data=comparison_df.to_csv(index=False),
        file_name="advantage_ai_algorithm_arena.csv",
        mime="text/csv",
        width="stretch"
    )

# ==================================================
# AI LEARNING JOURNEY
# ==================================================

st.divider()

st.title("🧠 AI Learning Journey")

st.write(
    "Discover how an advertisement-selection algorithm "
    "learns from clicks and improves its decisions over time."
)

st.info(
    "The charts show how the algorithm's estimated "
    "Click-Through Rate changes as it gathers more data."
)

if st.button("🚀 Start Learning Journey", width="stretch"):

    with st.spinner("Observing how the algorithm learns..."):

        learning_results = run_simulation(
            algorithm=ALGORITHMS[selected_algorithm],
            probabilities=AD_PROBABILITIES,
            num_rounds=num_rounds,
            epsilon=epsilon,
            seed=101
        )

        st.session_state["learning_results"] = learning_results
        st.session_state["learning_algorithm"] = selected_algorithm

if "learning_results" in st.session_state:

    learning_results = st.session_state["learning_results"]

    learning_algorithm = st.session_state["learning_algorithm"]

    st.subheader(f"Learning with {learning_algorithm}")

    # Estimated CTR history
    estimated_data = []

    for ad_number in range(len(AD_PROBABILITIES)):

        for round_number, estimate in enumerate(
            learning_results["estimated_ctr_history"][:, ad_number],
            start=1
        ):

            estimated_data.append({
                "Round": round_number,
                "Advertisement": f"Ad {ad_number}",
                "CTR": estimate * 100,
                "Type": "Learned CTR"
            })

            estimated_data.append({
                "Round": round_number,
                "Advertisement": f"Ad {ad_number}",
                "CTR": AD_PROBABILITIES[ad_number] * 100,
                "Type": "Actual CTR"
            })

    estimated_df = pd.DataFrame(estimated_data)

    st.subheader("📈 How the Algorithm Learns Each Advertisement")

    learning_chart = px.line(
        estimated_df,
        x="Round",
        y="CTR",
        color="Advertisement",
        line_dash="Type",
        title="Actual CTR vs Estimated CTR"
    )

    st.plotly_chart(learning_chart, width="stretch")

    # Advertisement selection history
    selection_data = []

    for ad_number in range(len(AD_PROBABILITIES)):

        for round_number, count in enumerate(
            learning_results["selection_history"][:, ad_number],
            start=1
        ):

            selection_data.append({
                "Round": round_number,
                "Advertisement": f"Ad {ad_number}",
                "Selections": count
            })

    selection_df = pd.DataFrame(selection_data)

    st.subheader("🎯 How Advertisement Choices Change Over Time")

    selection_chart = px.line(
        selection_df,
        x="Round",
        y="Selections",
        color="Advertisement",
        title="Cumulative Advertisement Selections"
    )

    st.plotly_chart(selection_chart, width="stretch")

    # Learning summary
    st.subheader("💡 What Did the Algorithm Learn?")

    best_estimated_ad = int(
        learning_results["ad_selections"].argmax()
    )

    st.write(
        f"The algorithm used was **{learning_algorithm}**."
    )

    st.write(
        f"It generated **{learning_results['total_clicks']} clicks**."
    )

    st.write(
        f"Its final estimated CTR for Ad {best_estimated_ad} "
        f"was **{learning_results['ad_rewards'][best_estimated_ad] / learning_results['ad_selections'][best_estimated_ad] * 100:.2f}%**."
        if learning_results["ad_selections"][best_estimated_ad] > 0
        else "No advertisement selections were recorded."
    )

# ==================================================
# SMART INSIGHTS
# ==================================================

st.divider()

st.title("💡 Smart Insights")

st.write(
    "AI-powered explanations of advertisement "
    "selection experiments and algorithm performance."
)

if "arena_results" in st.session_state:

    arena_results = st.session_state["arena_results"]

    insight_df = pd.DataFrame([
        {
            "Algorithm": name,
            "Average CTR": data["average_ctr"],
            "Average Clicks": data["average_clicks"],
            "CTR Variation": data["ctr_std"],
            "Average Regret": data["average_regrets"][-1]
        }
        for name, data in arena_results.items()
    ])

    # Best CTR
    best_ctr = insight_df.loc[
        insight_df["Average CTR"].idxmax()
    ]

    # Lowest regret
    lowest_regret = insight_df.loc[
        insight_df["Average Regret"].idxmin()
    ]

    # Most consistent
    most_consistent = insight_df.loc[
        insight_df["CTR Variation"].idxmin()
    ]

    st.subheader("🏆 Performance Champion")

    st.success(
        f"{best_ctr['Algorithm']} achieved the highest "
        f"average CTR of {best_ctr['Average CTR']:.2f}% "
        f"across the experiments."
    )

    st.subheader("📉 Learning Efficiency")

    st.write(
        f"**{lowest_regret['Algorithm']}** had the lowest "
        f"average cumulative regret "
        f"({lowest_regret['Average Regret']:.2f}). "
        "Lower regret means fewer expected clicks were "
        "missed compared with always selecting the best ad."
    )

    st.subheader("🎯 Consistency")

    st.write(
        f"**{most_consistent['Algorithm']}** had the lowest "
        f"CTR standard deviation "
        f"({most_consistent['CTR Variation']:.2f} percentage points). "
        "This indicates more consistent results across runs."
    )

    st.subheader("📊 Complete Performance Analysis")

    st.dataframe(
        insight_df.round(2),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("🧠 What Should We Understand?")

    st.write(
        "1. A higher CTR means a larger proportion of "
        "advertisement selections resulted in clicks."
    )

    st.write(
        "2. Lower regret means the algorithm performed "
        "closer to the best possible advertisement choice."
    )

    st.write(
        "3. Lower CTR variation indicates more consistent "
        "performance across independent experiments."
    )

    st.caption(
        "Insights are generated from simulation metrics. "
        "They describe these experiments and do not guarantee "
        "the same performance in real advertising campaigns."
    )

else:

    st.warning(
        "Run the Algorithm Arena first to generate "
        "comparison results for Smart Insights."
    )

# ==================================================
# EXPERIMENT LAB
# ==================================================

import numpy as np
from src.evaluation import run_epsilon_experiments

st.divider()

st.title("🧪 Experiment Lab")

st.write(
    "Experiment with different exploration rates "
    "and discover how they affect Epsilon-Greedy performance."
)

st.subheader("⚙️ Configure Your Experiment")

lab_col1, lab_col2 = st.columns(2)

with lab_col1:
    lab_rounds = st.slider(
        "Simulation Rounds",
        min_value=100,
        max_value=5000,
        value=1000,
        step=100,
        key="lab_rounds"
    )

with lab_col2:
    lab_experiments = st.slider(
        "Number of Experiments",
        min_value=10,
        max_value=100,
        value=30,
        step=10,
        key="lab_experiments"
    )

st.write("The experiment will test these epsilon values:")

epsilon_values = np.round(
    np.arange(0.05, 0.51, 0.05),
    2
).tolist()

st.write(", ".join(str(value) for value in epsilon_values))

if st.button("🔬 Run Experiment Lab", width="stretch"):

    with st.spinner("Testing different exploration rates..."):

        lab_results = run_epsilon_experiments(
            epsilon_values=epsilon_values,
            epsilon_algorithm=select_epsilon_greedy_ad,
            probabilities=AD_PROBABILITIES,
            num_rounds=lab_rounds,
            num_experiments=lab_experiments
        )

        st.session_state["lab_results"] = lab_results

if "lab_results" in st.session_state:

    lab_results = st.session_state["lab_results"]

    lab_df = pd.DataFrame({
        "Epsilon": list(lab_results.keys()),
        "Average CTR (%)": list(lab_results.values())
    })

    st.subheader("📊 Epsilon Experiment Results")

    st.dataframe(
        lab_df.round(2),
        use_container_width=True,
        hide_index=True
    )

    lab_chart = px.line(
        lab_df,
        x="Epsilon",
        y="Average CTR (%)",
        markers=True,
        title="Effect of Exploration Rate on Average CTR"
    )

    st.plotly_chart(
        lab_chart,
        width="stretch"
    )

    best_epsilon = lab_df.loc[
        lab_df["Average CTR (%)"].idxmax()
    ]

    st.success(
        f"Best tested epsilon: {best_epsilon['Epsilon']:.2f} "
        f"with an average CTR of "
        f"{best_epsilon['Average CTR (%)']:.2f}%."
    )

    st.caption(
        "The best value is based on the tested settings and "
        "random simulation runs. It is not guaranteed to be "
        "the best value for every environment."
    )

    st.download_button(
        "📥 Download Experiment Results",
        data=lab_df.to_csv(index=False),
        file_name="advantage_ai_experiment_lab.csv",
        mime="text/csv",
        width="stretch"
    )

# ==================================================
# PERFORMANCE REPORTS
# ==================================================

import io

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

st.divider()

st.title("📑 Performance Reports")

st.write(
    "Generate and download a detailed Excel report "
    "of your advertisement optimization experiments."
)

if "arena_results" in st.session_state:

    arena_results = st.session_state["arena_results"]

    report_comparison = pd.DataFrame([
        {
            "Algorithm": name,
            "Average Clicks": data["average_clicks"],
            "Average CTR (%)": data["average_ctr"],
            "CTR Standard Deviation": data["ctr_std"],
            "Average Regret": data["average_regrets"][-1]
        }
        for name, data in arena_results.items()
    ])

    report_selections = []

    for name, data in arena_results.items():

        for ad_number in range(len(AD_PROBABILITIES)):

            report_selections.append({
                "Algorithm": name,
                "Advertisement": f"Ad {ad_number}",
                "Average Selections": data["average_selections"][ad_number],
                "Estimated CTR (%)": data["estimated_ctr"][ad_number] * 100,
                "Simulated True CTR (%)": AD_PROBABILITIES[ad_number] * 100
            })

    report_ads = pd.DataFrame(report_selections)

    output = io.BytesIO()

    with pd.ExcelWriter(output, engine="openpyxl") as writer:

        report_comparison.to_excel(
            writer,
            sheet_name="Algorithm Comparison",
            index=False
        )

        report_ads.to_excel(
            writer,
            sheet_name="Advertisement Analysis",
            index=False
        )

        if "lab_results" in st.session_state:

            lab_report = pd.DataFrame({
                "Epsilon": list(
                    st.session_state["lab_results"].keys()
                ),
                "Average CTR (%)": list(
                    st.session_state["lab_results"].values()
                )
            })

            lab_report.to_excel(
                writer,
                sheet_name="Experiment Lab",
                index=False
            )

    output.seek(0)

    st.subheader("📊 Report Preview")

    st.write("Algorithm Comparison")

    st.dataframe(
        report_comparison.round(2),
        use_container_width=True,
        hide_index=True
    )

    st.write("Advertisement Analysis")

    st.dataframe(
        report_ads.round(2),
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        label="📥 Download Complete Excel Report",
        data=output.getvalue(),
        file_name="AdVantage_AI_Performance_Report.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        width="stretch"
    )

    st.success(
        "Your performance report is ready to download!"
    )

else:

    st.warning(
        "Please run the Algorithm Arena first "
        "to generate the performance report."
    )
    import time
from src.environment import generate_reward

st.divider()
st.title("⚔️ Live Ad Battle")
st.write("Watch all three algorithms compete in a live advertisement selection battle!")

battle_rounds = st.slider(
    "Number of Battle Rounds",
    min_value=100,
    max_value=1000,
    value=300,
    step=100,
    key="live_battle_rounds"
)

if st.button("🚀 Start Live Ad Battle", width="stretch"):

    battle_data = {}

    for name, algorithm in ALGORITHMS.items():
        battle_data[name] = {
            "algorithm": algorithm,
            "selections": np.zeros(len(AD_PROBABILITIES), dtype=int),
            "rewards": np.zeros(len(AD_PROBABILITIES), dtype=int),
            "clicks": 0,
            "rng": np.random.default_rng(42)
        }

    history = []
    chart_area = st.empty()
    metrics_area = st.empty()
    progress = st.progress(0)

    for round_number in range(1, battle_rounds + 1):

        for name, data in battle_data.items():

            selected_ad = data["algorithm"](
                data["selections"],
                data["rewards"],
                epsilon,
                data["rng"]
            )

            reward = generate_reward(
                selected_ad,
                AD_PROBABILITIES,
                data["rng"]
            )

            data["selections"][selected_ad] += 1
            data["rewards"][selected_ad] += reward
            data["clicks"] += reward

        if round_number % 5 == 0 or round_number == battle_rounds:

            for name, data in battle_data.items():
                history.append({
                    "Round": round_number,
                    "Algorithm": name,
                    "Cumulative Clicks": data["clicks"],
                    "CTR (%)": data["clicks"] / round_number * 100
                })

            history_df = pd.DataFrame(history)

            with chart_area.container():
                st.subheader("Live Cumulative Clicks")
                clicks_chart = history_df.pivot(
                    index="Round",
                    columns="Algorithm",
                    values="Cumulative Clicks"
                )
                st.line_chart(clicks_chart)

                st.subheader("Live CTR Comparison")
                ctr_chart = history_df.pivot(
                    index="Round",
                    columns="Algorithm",
                    values="CTR (%)"
                )
                st.line_chart(ctr_chart)

            with metrics_area.container():
                st.subheader(f"Battle Results – Round {round_number}")

                columns = st.columns(3)

                for column, (name, data) in zip(
                    columns,
                    battle_data.items()
                ):
                    column.metric(
                        name,
                        f'{data["clicks"]} Clicks',
                        f'{data["clicks"] / round_number * 100:.2f}% CTR'
                    )

            progress.progress(round_number / battle_rounds)
            time.sleep(0.02)

    winner = max(
        battle_data,
        key=lambda name: battle_data[name]["clicks"]
    )

    st.success(f"🏆 Battle completed! Highest clicks: {winner}")

    final_results = pd.DataFrame([
        {
            "Algorithm": name,
            "Total Clicks": data["clicks"],
            "Final CTR (%)": data["clicks"] / battle_rounds * 100
        }
        for name, data in battle_data.items()
    ])

    st.subheader("Final Battle Results")
    st.dataframe(final_results, hide_index=True)

    st.download_button(
        "⬇️ Download Battle Results",
        final_results.to_csv(index=False),
        "AdVantage_AI_Live_Battle.csv",
        mime="text/csv"
    )




