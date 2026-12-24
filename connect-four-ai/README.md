
# Connect Four AI — Alpha-Beta Pruning vs. Monte Carlo Tree Search

Author: Abdul Ennin

Course: Introduction to Artificial Intelligence, Marquette University

## Overview

This project explores adversarial search and intelligent decision-making by comparing Alpha-Beta Pruning and Monte Carlo Tree Search (MCTS) in a Connect Four environment.

The objective was to evaluate the effectiveness, computational performance, and decision-making capabilities of both algorithms under a 15-second time constraint per move.

## Methodology

- Minimax search with alpha-beta pruning
- Iterative deepening
- Heuristic board evaluation
- Monte Carlo Tree Search
- Random simulations and backpropagation of search outcomes
- Time-constrained decision-making
- Automated simulations across 30 games

Each algorithm started 15 games to reduce the influence of first-move advantage.

## Results

| Starting Algorithm | Alpha-Beta Wins | MCTS Wins | Draws |
|---|---:|---:|---:|
| Alpha-Beta | 9 | 6 | 0 |
| MCTS | 7 | 8 | 0 |
| Total | 16 | 14 | 0 |

### Computational Performance

| Metric | Alpha-Beta | MCTS |
|---|---:|---:|
| Win Rate | 53.33% | 46.67% |
| Average Move Time | 9.795s | 14.521s |
| Total Moves | 494 | 493 |
| Average Search Effort | Depth 11.13 | 197,180 simulations |

## Key Findings

- Alpha-beta pruning achieved a slightly higher win rate while using less time per move on average.
- MCTS explored a large number of simulated outcomes to guide its decisions.
- Both algorithms remained within the 15-second move limit according to the original experiment report.
- Heuristic design, search depth, move ordering, and simulation strategies influence algorithm performance.
- The results illustrate the trade-offs between heuristic-based search and simulation-based decision-making.

## Technologies Used

- Python
- NumPy
- AIMA Python Framework
- Multiprocessing
- CSV and JSON

## Applications

Adversarial search and simulation-based decision-making techniques have applications in game AI, automated planning, optimization, and intelligent decision-support systems.

## Attribution

The implementation uses the AIMA Python framework and course-provided materials. Generative AI was used to assist with debugging and code development.

AIMA Python: https://github.com/aimacode/aima-python

## Limitations and Reproducibility

The experiment consisted of 30 games, which is insufficient to establish the universal superiority of either algorithm.

The results are documented from the original coursework report. The original AIMA dependency and raw experiment output files are not included in this repository, so the program is not independently runnable as published.
