
# Reinforcement Learning — Gridworld Navigation

Author: Abdul Ennin

Course: Introduction to Artificial Intelligence, Marquette University

## Overview

This project investigates how an artificial intelligence agent learns to make decisions through interaction with an uncertain environment.

Two Gridworld environments were developed to compare Q-learning and value iteration, while examining how different exploration rates influence learning, decision-making, and performance.

## How It Works

### 1. Create the Environment

Two grid-based environments were developed containing starting positions, goals, obstacles, and penalty locations.

The agent can move up, down, left, or right. However, movement is uncertain: the intended direction occurs with an 80% probability, while either sideways direction occurs with a 10% probability.

### 2. Define Rewards

The agent receives feedback based on its actions.

| Outcome | Reward |
|---|---:|
| Reaches the goal | +1.00 |
| Enters a penalty location | -1.00 |
| Takes an ordinary step | -0.04 |

This reward system encourages the agent to reach its destination efficiently while avoiding negative outcomes.

### 3. Implement Q-Learning

The agent begins without knowledge of which actions are best.

Through repeated interactions, it updates a table of estimated action values based on the rewards it receives and the expected value of future actions.

Over time, the agent learns which decisions are more likely to produce favorable outcomes.

### 4. Balance Exploration and Exploitation

Two exploration rates were compared:

- Epsilon = 0.05: 5% probability of selecting a random action.
- Epsilon = 0.30: 30% probability of selecting a random action.

This experiment examines whether exploring more frequently leads to better learning outcomes.

### 5. Implement Value Iteration

Value iteration was implemented as a planning benchmark.

Unlike Q-learning, which learns through experience, value iteration uses known transition probabilities and rewards to calculate the best expected decisions.

### 6. Train and Evaluate

Each Q-learning configuration was trained for 2,000 episodes across five independent random seeds.

Performance was evaluated periodically using 100 evaluation episodes per run, with no further exploration or learning during evaluation.

## Experimental Settings

| Parameter | Value |
|---|---:|
| Training episodes per run | 2,000 |
| Learning rate (alpha) | 0.1 |
| Discount factor (gamma) | 0.9 |
| Exploration rates | 0.05 and 0.30 |
| Random seeds per configuration | 5 |
| Evaluation episodes per checkpoint | 100 |
| Maximum steps per episode | 200 |

## Results

| Environment | Method | Mean Discounted Return | Goal Success Rate |
|---|---|---:|---:|
| Grid B | Q-learning (0.05) | 0.3790 | 98.2% |
| Grid B | Q-learning (0.30) | 0.3669 | 98.6% |
| Grid B | Value Iteration | 0.3856 | 98.4% |
| Grid C | Q-learning (0.05) | 0.1817 | 98.8% |
| Grid C | Q-learning (0.30) | 0.1804 | 99.8% |
| Grid C | Value Iteration | 0.1833 | 97.0% |

## Learning Curves

### Gridworld B

![Gridworld B Learning Curve](results/grid_B_learning.png)

### Gridworld C

![Gridworld C Learning Curve](results/grid_C_learning.png)

The learning curves show how the agent's performance changes as it gains experience. Error bars represent the sample standard deviation across five runs.

![Gridworld Environments](results/gridworld_environments.png)

The agent learns to navigate from the blue starting
position to the green goal while avoiding red penalty
locations and gray obstacles.

## Key Findings

- Both Q-learning configurations learned effective navigation policies.
- Most performance improvements occurred within the first 500 training episodes.
- Lower exploration produced slightly higher average discounted returns in both environments.
- Higher exploration improved state-action coverage but required more interactions during training.
- Gridworld C required more interactions and produced lower average returns than Gridworld B.
- Value iteration provided a useful benchmark for evaluating learned policies.

## Applications

Reinforcement learning can be applied to robotic navigation, resource allocation, inventory management, automated decision-making, and optimization under uncertainty.

## Technologies Used

- Python
- Matplotlib
- Q-Learning
- Markov Decision Processes
- Value Iteration
- Temporal-Difference Learning
- Unit Testing

## Run the Project

Install dependencies:

python -m pip install -r requirements.txt

Run the experiment:

python src/main.py

Run the unit tests:

python -m unittest discover -s tests -v

The generated results and visualizations are saved in the results directory.

## Limitations

The environments are small and discrete. Performance in these simulations does not guarantee similar results in more complex environments. Finite training and stochastic movement also introduce variability, and the observed differences between methods do not establish statistical superiority.

Generative AI assisted with debugging and code development.
