import random

# This order also determines how greedy ties are broken.
ACTIONS = ("UP", "RIGHT", "DOWN", "LEFT")

# Changes to (row, column) for each direction.
MOVES = {
    "UP": (1, 0),
    "RIGHT": (0, 1),
    "DOWN": (-1, 0),
    "LEFT": (0, -1),
}

# Possible sideways slips for each attempted action.
SLIPS = {
    "UP": ("LEFT", "RIGHT"),
    "RIGHT": ("UP", "DOWN"),
    "DOWN": ("RIGHT", "LEFT"),
    "LEFT": ("DOWN", "UP"),
}


class Gridworld:
    def __init__(self, name, rows, columns, walls, goal, pits):
        self.name = name
        self.rows = rows
        self.columns = columns
        self.walls = set(walls)
        self.goal = goal
        self.pits = set(pits)
        self.terminals = self.pits | {self.goal}
        self.start = (1, 1)

        # Include every valid cell, including terminals.
        self.states = [
            (row, column)
            for row in range(1, rows + 1)
            for column in range(1, columns + 1)
            if (row, column) not in self.walls
        ]

        self.nonterminal_states = [
            state for state in self.states
            if state not in self.terminals
        ]

    def move(self, state, direction):
        """Apply one actual direction, handling walls and boundaries."""
        row_change, column_change = MOVES[direction]

        next_state = (
            state[0] + row_change,
            state[1] + column_change,
        )

        row, column = next_state

        # Blocked moves leave the agent in its current cell.
        if (
            row < 1
            or row > self.rows
            or column < 1
            or column > self.columns
            or next_state in self.walls
        ):
            return state

        return next_state

    def reward(self, next_state):
        """Terminal-entry rewards replace the ordinary step reward."""
        if next_state == self.goal:
            return 1.0
        if next_state in self.pits:
            return -1.0
        return -0.04

    def transition_probabilities(self, state, action):
        """True model: used by the simulator and planning baseline."""
        if state in self.terminals:
            raise ValueError("Terminal states have no actions.")

        directions = (action,) + SLIPS[action]
        probabilities = (0.8, 0.1, 0.1)
        outcomes = {}

        for direction, probability in zip(directions, probabilities):
            next_state = self.move(state, direction)

            # Combine outcomes that reach the same cell.
            outcomes[next_state] = (
                outcomes.get(next_state, 0.0) + probability
            )

        return outcomes

    def step(self, state, action, rng):
        """Sample one transition using the supplied random generator."""
        outcomes = self.transition_probabilities(state, action)
        draw = rng.random()
        cumulative_probability = 0.0

        for next_state, probability in outcomes.items():
            cumulative_probability += probability
            if draw < cumulative_probability:
                break

        reward = self.reward(next_state)
        terminated = next_state in self.terminals

        return next_state, reward, terminated


def create_gridworlds():
    grid_b = Gridworld(
        name="B",
        rows=3,
        columns=4,
        walls={(2, 2)},
        goal=(3, 4),
        pits={(2, 4)},
    )

    grid_c = Gridworld(
        name="C",
        rows=4,
        columns=5,
        walls={(2, 2), (3, 2)},
        goal=(4, 5),
        pits={(3, 5), (1, 4)},
    )

    return grid_b, grid_c
ALPHA = 0.1
GAMMA = 0.9


def initialize_q(env):
    """Start all nonterminal state-action values at zero."""
    return {
        state: {action: 0.0 for action in ACTIONS}
        for state in env.nonterminal_states
    }


def greedy_action(q, state):
    """Choose the highest Q-value; break ties using ACTIONS order."""
    return max(ACTIONS, key=lambda action: q[state][action])


def epsilon_greedy(q, state, epsilon, rng):
    """Explore with probability epsilon; otherwise act greedily."""
    if rng.random() < epsilon:
        # All four actions are eligible, including blocked directions.
        return rng.choice(ACTIONS)

    return greedy_action(q, state)


def update_q(q, state, action, reward, next_state, terminated):
    """Learn from one sampled transition without consulting the model."""
    old_value = q[state][action]

    if terminated:
        # Terminal successors have no future rewards.
        target = reward
    else:
        best_next_value = max(q[next_state].values())
        target = reward + GAMMA * best_next_value

    td_error = target - old_value
    q[state][action] = old_value + ALPHA * td_error

    return target, td_error
CHECKPOINTS = (0, 500, 1000, 1500, 2000)
MAX_STEPS = 200
EVALUATION_EPISODES = 100


def evaluation_seed(grid_name, run_seed, checkpoint):
    """Use the same evaluation seeds across exploration rates."""
    grid_number = {"B": 1, "C": 2}[grid_name]
    return 1_000_000 * grid_number + 10_000 * run_seed + checkpoint


def evaluate(env, q, seed):
    """Evaluate a frozen greedy policy without changing Q."""
    rng = random.Random(seed)

    returns = []
    goals = 0
    pits = 0
    truncations = 0

    for episode in range(EVALUATION_EPISODES):
        state = env.start
        discounted_return = 0.0
        discount = 1.0

        for step in range(MAX_STEPS):
            # No exploration or learning during evaluation.
            action = greedy_action(q, state)
            next_state, reward, terminated = env.step(
                state, action, rng
            )

            discounted_return += discount * reward
            discount *= GAMMA
            state = next_state

            if terminated:
                if state == env.goal:
                    goals += 1
                else:
                    pits += 1
                break
        else:
            # The loop ended without reaching a terminal.
            truncations += 1

        # A truncated return excludes rewards beyond the time limit.
        returns.append(discounted_return)

    return {
        "mean_return": sum(returns) / EVALUATION_EPISODES,
        "goal_fraction": goals / EVALUATION_EPISODES,
        "pit_fraction": pits / EVALUATION_EPISODES,
        "truncation_fraction": truncations / EVALUATION_EPISODES,
    }


def train_run(env, epsilon, seed, episodes=2000):
    """Train one fresh Q-table and record checkpoint evaluations."""
    # Evaluation creates its own RNG and cannot affect this one.
    training_rng = random.Random(seed)
    q = initialize_q(env)

    visits = {
        state: {action: 0 for action in ACTIONS}
        for state in env.nonterminal_states
    }

    total_transitions = 0
    training_pits = 0
    training_truncations = 0
    checkpoint_results = []

    def record_checkpoint(checkpoint):
        metrics = evaluate(
            env,
            q,
            evaluation_seed(env.name, seed, checkpoint),
        )

        checkpoint_results.append({
            "grid": env.name,
            "epsilon": epsilon,
            "seed": seed,
            "checkpoint": checkpoint,
            **metrics,
        })

    # Evaluate the initial all-zero Q-table.
    record_checkpoint(0)

    for episode in range(1, episodes + 1):
        state = env.start

        for step in range(MAX_STEPS):
            action = epsilon_greedy(
                q, state, epsilon, training_rng
            )

            next_state, reward, terminated = env.step(
                state, action, training_rng
            )

            visits[state][action] += 1
            total_transitions += 1

            # A time limit does not make this transition terminal.
            update_q(
                q, state, action, reward, next_state, terminated
            )

            state = next_state

            if terminated:
                if state in env.pits:
                    training_pits += 1
                break
        else:
            training_truncations += 1

        if episode in CHECKPOINTS:
            record_checkpoint(episode)

    never_visited = sum(
        count == 0
        for action_counts in visits.values()
        for count in action_counts.values()
    )

    training_summary = {
        "grid": env.name,
        "epsilon": epsilon,
        "seed": seed,
        "training_episodes": episodes,
        "total_transitions": total_transitions,
        "training_pit_entries": training_pits,
        "training_truncations": training_truncations,
        "never_visited_pairs": never_visited,
    }

    return q, checkpoint_results, training_summary, visits
def value_iteration(env, tolerance=1e-8):
    # Start every state's value at zero.
    # Terminal values remain zero throughout.
    values = {state: 0.0 for state in env.states}
    sweeps = 0

    while True:
        # Copy the old values for a synchronous sweep.
        # Every calculation in this sweep uses the previous values.
        new_values = values.copy()
        largest_change = 0.0

        for state in env.nonterminal_states:
            action_values = []

            for action in ACTIONS:
                expected_return = 0.0

                # Planning can consult the true transition model.
                outcomes = env.transition_probabilities(state, action)

                for next_state, probability in outcomes.items():
                    reward = env.reward(next_state)

                    # No future rewards after entering a terminal.
                    if next_state in env.terminals:
                        target = reward
                    else:
                        target = reward + GAMMA * values[next_state]

                    expected_return += probability * target

                action_values.append(expected_return)

            # Select the best expected return across all four actions.
            new_values[state] = max(action_values)

            change = abs(new_values[state] - values[state])
            largest_change = max(largest_change, change)

        values = new_values
        sweeps += 1

        # Stop when the largest change is below the required threshold.
        if largest_change < tolerance:
            break

    # Build a table of planning action values.
    # This lets us reuse the same greedy evaluation function.
    planning_q = initialize_q(env)

    for state in env.nonterminal_states:
        for action in ACTIONS:
            expected_return = 0.0
            outcomes = env.transition_probabilities(state, action)

            for next_state, probability in outcomes.items():
                reward = env.reward(next_state)

                if next_state in env.terminals:
                    target = reward
                else:
                    target = reward + GAMMA * values[next_state]

                expected_return += probability * target

            planning_q[state][action] = expected_return

    return values, planning_q, sweeps
import csv
from pathlib import Path


def save_csv(path, rows):
    # Save a list of dictionaries as a CSV table.
    if not rows:
        return

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def policy_grid_rows(env, q, epsilon):
    # Record seed 0's Q maxima and greedy actions.
    # Keep walls and terminals clearly labeled.
    rows = []

    for row in range(env.rows, 0, -1):
        for column in range(1, env.columns + 1):
            state = (row, column)

            entry = {
                "grid": env.name,
                "epsilon": epsilon,
                "row": row,
                "column": column,
                "cell_type": "",
                "max_q": "",
                "greedy_action": "",
            }

            if state in env.walls:
                entry["cell_type"] = "WALL"
            elif state == env.goal:
                entry["cell_type"] = "GOAL +1"
            elif state in env.pits:
                entry["cell_type"] = "PIT -1"
            else:
                entry["cell_type"] = "ORDINARY"
                entry["max_q"] = max(q[state].values())
                entry["greedy_action"] = greedy_action(q, state)

            rows.append(entry)

    return rows


def run_experiments():
    # Save outputs in homework08/results, regardless of where
    # the script is launched.
    results_dir = Path(__file__).resolve().parent.parent / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_rows = []
    training_rows = []
    baseline_rows = []
    grid_rows = []
    coverage_rows = []

    for env in create_gridworlds():
        # Compute the planning baseline separately from learning.
        values, planning_q, sweeps = value_iteration(env)

        print(
            f"\nGrid {env.name}: "
            f"V*(start) = {values[env.start]:.8f}, "
            f"sweeps = {sweeps}"
        )

        # Evaluate planning using the five final-checkpoint seeds.
        # These match the learned policies' final evaluation seeds.
        for seed in range(5):
            metrics = evaluate(
                env,
                planning_q,
                evaluation_seed(env.name, seed, 2000),
            )

            baseline_rows.append({
                "grid": env.name,
                "seed": seed,
                "checkpoint": 2000,
                "optimal_start_value": values[env.start],
                "value_iteration_sweeps": sweeps,
                **metrics,
            })

        for epsilon in (0.05, 0.30):
            for seed in range(5):
                # train_run creates a fresh zero-initialized Q-table.
                q, checkpoints, summary, visits = train_run(
                    env, epsilon, seed
                )

                checkpoint_rows.extend(checkpoints)
                training_rows.append(summary)

                # Save counts for every nonterminal state-action pair.
                for state, action_counts in visits.items():
                    for action, count in action_counts.items():
                        coverage_rows.append({
                            "grid": env.name,
                            "epsilon": epsilon,
                            "seed": seed,
                            "row": state[0],
                            "column": state[1],
                            "action": action,
                            "training_visits": count,
                        })

                # The assignment requests final grids for seed 0.
                if seed == 0:
                    grid_rows.extend(
                        policy_grid_rows(env, q, epsilon)
                    )

                final = checkpoints[-1]

                print(
                    f"Grid {env.name}, epsilon={epsilon:.2f}, "
                    f"seed={seed}: "
                    f"return={final['mean_return']:.4f}, "
                    f"goal={final['goal_fraction']:.2f}, "
                    f"pits={summary['training_pit_entries']}, "
                    f"steps={summary['total_transitions']}"
                )

    # Save raw results before creating plots and summary tables.
    save_csv(results_dir / "checkpoints.csv", checkpoint_rows)
    save_csv(results_dir / "training_summary.csv", training_rows)
    save_csv(results_dir / "planning_baseline.csv", baseline_rows)
    save_csv(results_dir / "seed0_policy_grids.csv", grid_rows)
    save_csv(results_dir / "state_action_visits.csv", coverage_rows)

    print(f"\nResults saved to: {results_dir}")

    return checkpoint_rows, baseline_rows, results_dir

from statistics import mean, stdev


def summarize_results(checkpoint_rows, baseline_rows, results_dir):
    # Summarize all four final evaluation measures.
    measures = (
        "mean_return",
        "goal_fraction",
        "pit_fraction",
        "truncation_fraction",
    )

    summary_rows = []

    for grid in ("B", "C"):
        # Include both learned policies and the planning baseline.
        for method in ("Q epsilon=0.05", "Q epsilon=0.30", "Planning"):
            if method == "Planning":
                selected = [
                    row for row in baseline_rows
                    if row["grid"] == grid
                ]
            else:
                epsilon = 0.05 if method == "Q epsilon=0.05" else 0.30

                selected = [
                    row for row in checkpoint_rows
                    if row["grid"] == grid
                    and row["epsilon"] == epsilon
                    and row["checkpoint"] == 2000
                ]

            # Each group contains one evaluation mean per training seed.
            summary = {"grid": grid, "method": method}

            for measure in measures:
                observations = [row[measure] for row in selected]
                summary[f"{measure}_mean"] = mean(observations)
                summary[f"{measure}_sample_sd"] = stdev(observations)

            summary_rows.append(summary)

    save_csv(results_dir / "final_summary.csv", summary_rows)


def plot_learning(checkpoint_rows, results_dir):
    # Import plotting only when this function runs.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for grid in ("B", "C"):
        fig, ax = plt.subplots(figsize=(8, 5))

        for epsilon in (0.05, 0.30):
            averages = []
            deviations = []

            for checkpoint in CHECKPOINTS:
                # Collect the five run means at this checkpoint.
                returns = [
                    row["mean_return"]
                    for row in checkpoint_rows
                    if row["grid"] == grid
                    and row["epsilon"] == epsilon
                    and row["checkpoint"] == checkpoint
                ]

                averages.append(mean(returns))
                deviations.append(stdev(returns))

            # Error bars show sample SD across five run means.
            ax.errorbar(
                CHECKPOINTS,
                averages,
                yerr=deviations,
                marker="o",
                capsize=4,
                label=f"epsilon = {epsilon:.2f}",
            )

        ax.set_title(f"Gridworld {grid}: Greedy Policy Evaluation")
        ax.set_xlabel("Training episodes")
        ax.set_ylabel("Mean discounted return from start")
        ax.set_xticks(CHECKPOINTS)
        ax.grid(alpha=0.3)
        ax.legend()

        fig.tight_layout()
        fig.savefig(
            results_dir / f"grid_{grid}_learning.png",
            dpi=200,
        )
        plt.close(fig)
        from statistics import mean, stdev


def summarize_results(checkpoint_rows, baseline_rows, results_dir):
    # Summarize all four final evaluation measures.
    measures = (
        "mean_return",
        "goal_fraction",
        "pit_fraction",
        "truncation_fraction",
    )

    summary_rows = []

    for grid in ("B", "C"):
        # Include both learned policies and the planning baseline.
        for method in ("Q epsilon=0.05", "Q epsilon=0.30", "Planning"):
            if method == "Planning":
                selected = [
                    row for row in baseline_rows
                    if row["grid"] == grid
                ]
            else:
                epsilon = 0.05 if method == "Q epsilon=0.05" else 0.30

                selected = [
                    row for row in checkpoint_rows
                    if row["grid"] == grid
                    and row["epsilon"] == epsilon
                    and row["checkpoint"] == 2000
                ]

            # Each group contains one evaluation mean per training seed.
            summary = {"grid": grid, "method": method}

            for measure in measures:
                observations = [row[measure] for row in selected]
                summary[f"{measure}_mean"] = mean(observations)
                summary[f"{measure}_sample_sd"] = stdev(observations)

            summary_rows.append(summary)

    save_csv(results_dir / "final_summary.csv", summary_rows)


def plot_learning(checkpoint_rows, results_dir):
    # Import plotting only when this function runs.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for grid in ("B", "C"):
        fig, ax = plt.subplots(figsize=(8, 5))

        for epsilon in (0.05, 0.30):
            averages = []
            deviations = []

            for checkpoint in CHECKPOINTS:
                # Collect the five run means at this checkpoint.
                returns = [
                    row["mean_return"]
                    for row in checkpoint_rows
                    if row["grid"] == grid
                    and row["epsilon"] == epsilon
                    and row["checkpoint"] == checkpoint
                ]

                averages.append(mean(returns))
                deviations.append(stdev(returns))

            # Error bars show sample SD across five run means.
            ax.errorbar(
                CHECKPOINTS,
                averages,
                yerr=deviations,
                marker="o",
                capsize=4,
                label=f"epsilon = {epsilon:.2f}",
            )

        ax.set_title(f"Gridworld {grid}: Greedy Policy Evaluation")
        ax.set_xlabel("Training episodes")
        ax.set_ylabel("Mean discounted return from start")
        ax.set_xticks(CHECKPOINTS)
        ax.grid(alpha=0.3)
        ax.legend()

        fig.tight_layout()
        fig.savefig(
            results_dir / f"grid_{grid}_learning.png",
            dpi=200,
        )
        plt.close(fig)

if __name__ == "__main__":
    # Run training, save summary tables, and generate both plots.
    checkpoints, baselines, output_folder = run_experiments()
    summarize_results(checkpoints, baselines, output_folder)
    plot_learning(checkpoints, output_folder)

    print("Experiments, summary tables, and learning plots completed.")

