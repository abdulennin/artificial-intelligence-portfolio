import copy
import random
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

# Allow this test file to import src/main.py.
sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src"),
)

import main as hw


class ControlledRNG:
    # Control the exploration branch without testing random frequencies.
    def __init__(self, draw, chosen_action="UP"):
        self.draw = draw
        self.chosen_action = chosen_action
        self.choice_called = False

    def random(self):
        return self.draw

    def choice(self, actions):
        self.choice_called = True

        # Exploration must include every action, even blocked ones.
        assert tuple(actions) == hw.ACTIONS
        return self.chosen_action


class TestGridworld(unittest.TestCase):
    def test_probability_normalization(self):
        # Every nonterminal state-action distribution must sum to one.
        for env in hw.create_gridworlds():
            for state in env.nonterminal_states:
                for action in hw.ACTIONS:
                    outcomes = env.transition_probabilities(state, action)

                    self.assertAlmostEqual(sum(outcomes.values()), 1.0)
                    self.assertTrue(
                        all(probability > 0 for probability in outcomes.values())
                    )
                    self.assertTrue(
                        all(successor in env.states for successor in outcomes)
                    )

    def test_up_from_start(self):
        # Verify the exact successors requested in the assignment.
        for env in hw.create_gridworlds():
            outcomes = env.transition_probabilities((1, 1), "UP")

            self.assertEqual(
                set(outcomes),
                {(2, 1), (1, 1), (1, 2)},
            )
            self.assertAlmostEqual(outcomes[(2, 1)], 0.8)
            self.assertAlmostEqual(outcomes[(1, 1)], 0.1)
            self.assertAlmostEqual(outcomes[(1, 2)], 0.1)

    def test_blocked_moves(self):
        for env in hw.create_gridworlds():
            # Boundaries leave the agent in its current cell.
            self.assertEqual(env.move((1, 1), "LEFT"), (1, 1))
            self.assertEqual(env.move((1, 1), "DOWN"), (1, 1))

            # Moving right from (2,1) hits a wall in both grids.
            self.assertEqual(env.move((2, 1), "RIGHT"), (2, 1))

    def test_rewards_and_terminal_handling(self):
        # Force the intended direction by supplying a draw of zero.
        rng = ControlledRNG(0.0)

        for env in hw.create_gridworlds():
            goal_neighbor = (env.goal[0], env.goal[1] - 1)

            successor, reward, terminated = env.step(
                goal_neighbor, "RIGHT", rng
            )
            self.assertEqual(successor, env.goal)
            self.assertEqual(reward, 1.0)
            self.assertTrue(terminated)

            # Check entry into each pit.
            for pit in env.pits:
                left_neighbor = (pit[0], pit[1] - 1)
                successor, reward, terminated = env.step(
                    left_neighbor, "RIGHT", rng
                )
                self.assertEqual(successor, pit)
                self.assertEqual(reward, -1.0)
                self.assertTrue(terminated)

            # A blocked ordinary move still costs -0.04.
            successor, reward, terminated = env.step(
                env.start, "DOWN", rng
            )
            self.assertEqual(successor, env.start)
            self.assertEqual(reward, -0.04)
            self.assertFalse(terminated)

            # Terminal states must not allow another action.
            for terminal in env.terminals:
                with self.assertRaises(ValueError):
                    env.step(terminal, "UP", rng)

    def test_nonterminal_q_update(self):
        env, _ = hw.create_gridworlds()
        q = hw.initialize_q(env)

        q[(1, 2)]["RIGHT"] = 0.30
        q[(1, 3)]["UP"] = 0.60

        target, error = hw.update_q(
            q, (1, 2), "RIGHT", -0.04, (1, 3), False
        )

        # Hand calculation with training alpha=0.1:
        # target = -0.04 + 0.9(0.60) = 0.50
        # error = 0.50 - 0.30 = 0.20
        # updated Q = 0.30 + 0.1(0.20) = 0.32
        self.assertAlmostEqual(target, 0.50)
        self.assertAlmostEqual(error, 0.20)
        self.assertAlmostEqual(q[(1, 2)]["RIGHT"], 0.32)

    def test_terminal_q_update_ignores_successor_values(self):
        env, _ = hw.create_gridworlds()

        # Test both positive and negative terminal rewards.
        for terminal, reward in ((env.goal, 1.0), ((2, 4), -1.0)):
            q = hw.initialize_q(env)
            q[(1, 3)]["RIGHT"] = 0.10

            # Deliberately store large terminal values.
            # Correct terminal handling must ignore them.
            q[terminal] = {action: 100.0 for action in hw.ACTIONS}

            target, error = hw.update_q(
                q, (1, 3), "RIGHT", reward, terminal, True
            )

            self.assertEqual(target, reward)
            expected = 0.10 + 0.1 * (reward - 0.10)
            self.assertAlmostEqual(q[(1, 3)]["RIGHT"], expected)

    def test_epsilon_greedy_branches_and_ties(self):
        env, _ = hw.create_gridworlds()
        q = hw.initialize_q(env)

        # All zero values tie, so UP must win.
        self.assertEqual(hw.greedy_action(q, env.start), "UP")

        # RIGHT comes before LEFT when those two tie.
        q[env.start]["RIGHT"] = 1.0
        q[env.start]["LEFT"] = 1.0
        self.assertEqual(hw.greedy_action(q, env.start), "RIGHT")

        # A draw above epsilon must take the greedy branch.
        rng = ControlledRNG(0.9)
        self.assertEqual(
            hw.epsilon_greedy(q, env.start, 0.2, rng), "RIGHT"
        )
        self.assertFalse(rng.choice_called)

        # Force every possible choice through the random branch.
        for action in hw.ACTIONS:
            rng = ControlledRNG(0.0, action)
            self.assertEqual(
                hw.epsilon_greedy(q, env.start, 0.2, rng), action
            )
            self.assertTrue(rng.choice_called)

    def test_evaluation_preserves_q_and_rng(self):
        env, _ = hw.create_gridworlds()
        q = hw.initialize_q(env)
        before = copy.deepcopy(q)

        training_rng = random.Random(7)
        rng_before = training_rng.getstate()

        metrics = hw.evaluate(env, q, seed=123)

        # Evaluation must not change Q or the training RNG.
        self.assertEqual(q, before)
        self.assertEqual(training_rng.getstate(), rng_before)

        self.assertAlmostEqual(
            metrics["goal_fraction"]
            + metrics["pit_fraction"]
            + metrics["truncation_fraction"],
            1.0,
        )

    def test_identical_seeds_reproduce_training(self):
        env, _ = hw.create_gridworlds()

        # Short runs are sufficient to check reproducibility.
        first = hw.train_run(env, epsilon=0.30, seed=3, episodes=20)
        second = hw.train_run(env, epsilon=0.30, seed=3, episodes=20)

        self.assertEqual(first, second)

    def test_truncation_still_bootstraps(self):
        env, _ = hw.create_gridworlds()
        q = hw.initialize_q(env)

        # Make the first greedy action UP, with value 0.5.
        q[env.start]["UP"] = 0.5

        # Force a nonterminal self-transition and a one-step time limit.
        with (
            patch.object(hw, "initialize_q", return_value=q),
            patch.object(hw, "MAX_STEPS", 1),
            patch.object(
                env, "step", return_value=(env.start, -0.04, False)
            ),
        ):
            learned_q, _, summary, _ = hw.train_run(
                env, epsilon=0.0, seed=0, episodes=1
            )

        # target = -0.04 + 0.9(0.5) = 0.41
        # updated Q = 0.5 + 0.1(0.41 - 0.5) = 0.491
        self.assertAlmostEqual(learned_q[env.start]["UP"], 0.491)
        self.assertEqual(summary["training_truncations"], 1)
        self.assertEqual(summary["training_pit_entries"], 0)


if __name__ == "__main__":
    unittest.main()