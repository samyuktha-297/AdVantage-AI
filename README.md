# AdVantage AI – Intelligent Advertisement Selection & Optimization Platform

An interactive Machine Learning application that uses **Multi-Armed Bandit algorithms** to optimize advertisement selection and improve Click-Through Rate (CTR).

## Project Overview

Digital advertising platforms must decide which advertisement to display to users to maximize engagement and clicks.

Showing the same advertisement repeatedly may waste opportunities, while constantly trying new advertisements may reduce immediate engagement.

AdVantage AI addresses this challenge using reinforcement-learning-inspired Multi-Armed Bandit algorithms that balance exploration and exploitation.

## Problem Statement

How can an intelligent system select the most effective advertisement while continuously learning from user interactions and maximizing the overall Click-Through Rate?

## Proposed Solution

AdVantage AI simulates an advertisement environment containing multiple advertisements with different click probabilities.

It implements and compares three selection strategies:

- **Random:** Selects advertisements randomly.
- **Epsilon-Greedy:** Balances exploration and exploitation using an epsilon parameter.
- **Upper Confidence Bound (UCB):** Uses estimated rewards and an exploration bonus to select advertisements.

The system evaluates their performance using repeated experiments and visual analytics.

## Key Features

1. **Live Ad Battle:** Watch three algorithms compete through a live simulation.
2. **AI Learning Journey:** Understand how estimated advertisement performance evolves over time.
3. **Algorithm Arena:** Compare algorithms using clicks, CTR, cumulative reward and regret.
4. **Smart Insights:** Automatically summarize important performance findings.
5. **Experiment Lab:** Explore how different epsilon values affect Epsilon-Greedy performance.
6. **Performance Reports:** Download experiment results as formatted Excel reports.

Additional application sections include advertisement environment information, simulation controls, interactive charts and downloadable CSV results.

## Dataset

Dataset: `13_ad_selection_bandit_simulation.csv`

Original dataset dimensions: 5,000 rows × 6 columns.

Columns:
- `experiment_id`
- `round`
- `selected_ad_id`
- `click_reward`
- `estimated_ctr_after_choice`
- `simulated_true_ctr`

The dataset is used for understanding the advertisement environment and analyzing logged behavior.

**Simulation methodology:** The algorithms are evaluated in an independent Bernoulli reward environment. Each selected advertisement generates a simulated click or no-click reward using its assigned probability. This avoids incorrectly treating historical logged rewards as outcomes for advertisements that were not selected.

This is a synthetic simulation, not a connection to a real advertising platform or live user data.

## Algorithms Explained

### 1. Random Selection
Selects an advertisement randomly without considering previous rewards. It provides a baseline for comparison.

### 2. Epsilon-Greedy
Balances exploration and exploitation:
- Exploration: Selects a random advertisement.
- Exploitation: Selects the advertisement with the highest estimated CTR.
- Epsilon controls the probability of exploration.

### 3. Upper Confidence Bound (UCB)
Selects advertisements using estimated CTR and an exploration bonus. Advertisements with fewer selections can receive higher exploration scores.

### Exploration vs Exploitation

Exploration discovers potentially better advertisements, while exploitation uses the current best-known advertisement to maximize clicks.

## Technology Stack

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Plotly
- Streamlit
- OpenPyXL

## Project Structure

```text
AdVantage-AI/
│
├── data/
│   └── 13_ad_selection_bandit_simulation.csv
│
├── src/
│   ├── __init__.py
│   ├── environment.py
│   ├── algorithms.py
│   ├── simulator.py
│   └── evaluation.py
│
├── notebooks/
├── reports/
├── assets/
│
├── app.py
├── streamlit_app.py
├── test_engine.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Execution

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd AdVantage-AI
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Launch the application

```bash
streamlit run streamlit_app.py
```

Open the local URL displayed in the terminal.

## Evaluation Metrics

- Total Clicks
- Click-Through Rate (CTR)
- Average Cumulative Reward
- Cumulative Regret
- Advertisement Selection Distribution
- Estimated CTR
- Mean Squared Error (MSE)
- CTR Standard Deviation
- Approximate Confidence Interval

## Learning Outcomes

Through this project, the following concepts are explored:

- Multi-Armed Bandit problems
- Exploration vs. Exploitation
- Reinforcement-learning-inspired decision making
- Random, Epsilon-Greedy and UCB algorithms
- Simulation and repeated experimentation
- Performance evaluation and visualization
- Interactive dashboard development using Streamlit

## Future Enhancements

- Integration with real advertising campaign data.
- Contextual Multi-Armed Bandit algorithms.
- More advanced recommendation strategies.
- Persistent experiment history.
- Deployment as a publicly accessible web application.

## Project Status

Core simulation engine and interactive dashboard features implemented. Final validation, documentation and GitHub setup in progress.

---

**AdVantage AI – Learn, Experiment, Compare and Optimize.**
## How to Use AdVantage AI

1. Launch the application using Streamlit.
2. Select an advertisement selection algorithm.
3. Configure the number of simulation rounds.
4. Adjust the epsilon parameter for Epsilon-Greedy.
5. Run the simulation.
6. Explore the Algorithm Arena to compare strategies.
7. Visit AI Learning Journey to understand the learning process.
8. Use Experiment Lab to experiment with epsilon values.
9. Explore Smart Insights for automatic performance analysis.
10. Download Excel and CSV reports from the application.

## Testing

Run the following command to validate the simulation engine:

```bash
python test_engine.py