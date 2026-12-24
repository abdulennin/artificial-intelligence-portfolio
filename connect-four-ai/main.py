"""Connect Four experiment adapted from AIMA and the learning notebook."""
import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import random
import statistics
import sys
import time
import weakref
from aima.games import ConnectFour, alpha_beta_cutoff_search
from aima.utils import MCT_Node, ucb

VERSION = "supervised-v1"
def score_window(window, player):
    """Score unblocked groups: three pieces ±50, two pieces ±10."""
    opponent = 'O' if player == 'X' else 'X'
    our_count = window.count(player)
    opponent_count = window.count(opponent)
    empty_count = window.count('.')
    if our_count == 3 and empty_count == 1:
        return 50
    elif our_count == 2 and empty_count == 2:
        return 10
    elif opponent_count == 3 and empty_count == 1:
        return -50
    elif opponent_count == 2 and empty_count == 2:
        return -10
    return 0

def evaluate_board(state, game, player):
    """Sum four-space windows and center control; terminal wins dominate."""
    if game.terminal_test(state):
        return 100000 * game.utility(state, player)
    board = state.board
    score = 0
    directions = [(0, 1), (1, 0), (1, 1), (1, -1)]
    for row in range(1, game.h + 1):
        for column in range(1, game.v + 1):
            for row_step, column_step in directions:
                end_row = row + 3 * row_step
                end_column = column + 3 * column_step
                if 1 <= end_row <= game.h and 1 <= end_column <= game.v:
                    window = []
                    for i in range(4):
                        position = (row + i * row_step, column + i * column_step)
                        window.append(board.get(position, '.'))
                    score += score_window(window, player)
    opponent = 'O' if player == 'X' else 'X'
    center_column = (game.v + 1) // 2
    for row in range(1, game.h + 1):
        piece = board.get((row, center_column), '.')
        if piece == player:
            score += 3
        elif piece == opponent:
            score -= 3
    return score

class SearchTimeout(Exception):
    pass

def timed_alpha_beta(state, game, time_limit=15, progress=None, finish=None):
    """Call AIMA cutoff search at increasing depths; keep completed results."""
    start = time.perf_counter()
    deadline = start + time_limit - 0.5
    legal_moves = game.actions(state)
    if game.terminal_test(state) or not legal_moves:
        return (None, 0, time.perf_counter() - start)
    player = game.to_move(state)
    best_move = legal_moves[0]
    completed_depth = 0
    depth = 1
    while depth <= len(state.moves):

        def cutoff_test(search_state, current_depth):
            if time.perf_counter() >= deadline:
                raise SearchTimeout()
            return current_depth >= depth or game.terminal_test(search_state)
        try:
            move = alpha_beta_cutoff_search(state, game, cutoff_test=cutoff_test, eval_fn=lambda s: evaluate_board(s, game, player))
        except SearchTimeout:
            break
        best_move = move
        completed_depth = depth
        if progress is not None:
            progress[8] = legal_moves.index(best_move)
            progress[9] = completed_depth
        depth += 1
    elapsed = time.perf_counter() - start
    if finish is not None:
        finish(best_move, completed_depth, elapsed)
    return (best_move, completed_depth, elapsed)

def timed_mcts(state, game, time_limit=15, seed=0, progress=None, finish=None):
    """Adapt AIMA selection/expansion/playout/backpropagation to a deadline."""
    start = time.perf_counter()
    deadline = start + time_limit - 0.5
    rng = random.Random(seed)
    legal_moves = game.actions(state)
    if game.terminal_test(state) or not legal_moves:
        return (None, 0, time.perf_counter() - start)

    def check_time():
        if time.perf_counter() >= deadline:
            raise SearchTimeout()

    def select(node):
        while node.children:
            check_time()
            node = max(node.children, key=ucb)
        return node

    def expand(node):
        check_time()
        if not node.children and (not game.terminal_test(node.state)):
            children = {}
            for action in game.actions(node.state):
                check_time()
                child = MCT_Node(state=game.result(node.state, action), parent=weakref.proxy(node))
                children[child] = action
            node.children = children
        return select(node)

    def simulate(simulation_state):
        player = game.to_move(simulation_state)
        while not game.terminal_test(simulation_state):
            check_time()
            action = rng.choice(game.actions(simulation_state))
            simulation_state = game.result(simulation_state, action)
        return -game.utility(simulation_state, player)

    def backprop(node, utility):
        root_action = None
        while node is not None:
            if node.parent is not None and node.parent.parent is None:
                root_action = next(p for p in node.state.board if p not in state.board)
            if utility > 0:
                node.U += utility
            node.N += 1
            utility = -utility
            node = node.parent
        return root_action
    root = MCT_Node(state=state)
    simulations = 0
    while time.perf_counter() < deadline:
        try:
            leaf = select(root)
            child = expand(leaf)
            result = simulate(child.state)
            check_time()
            root_action = backprop(child, result)
            simulations += 1
            if progress is not None:
                progress[legal_moves.index(root_action)] += 1
                progress[7] = simulations
        except SearchTimeout:
            break
    best_move = legal_moves[0]
    if root.children:
        most_visited = max(root.children, key=lambda node: node.N)
        best_move = root.children[most_visited]
    elapsed = time.perf_counter() - start
    if finish is not None:
        finish(best_move, simulations, elapsed)
    return (best_move, simulations, elapsed)


def search_worker(connection, method, state, limit, seed, progress):
    """Initialize before the move clock, then search in an isolated process."""
    try:
        game = ConnectFour(h=6, v=7, k=4)
        connection.send(("ready",))
        connection.recv()

        def finish(move, effort, search_seconds):
            # Publish the final choice before Python destroys the large tree.
            connection.send(("result", move, effort, search_seconds))
            connection.close()
            os._exit(0)

        if method == "alpha_beta":
            timed_alpha_beta(state, game, limit, progress, finish)
        else:
            timed_mcts(state, game, limit, seed, progress, finish)
    except BaseException as error:
        try:
            connection.send(("error", repr(error)))
        finally:
            connection.close()
            os._exit(1)


def choose_move(method, state, game, limit, seed):
    """Monitor the worker; return its result without waiting for tree cleanup."""
    context = mp.get_context("spawn")
    parent, child = context.Pipe()
    progress = context.RawArray("q", 10)
    process = context.Process(target=search_worker,
        args=(child, method, state, limit, seed, progress))
    setup_start = time.perf_counter()
    process.start()
    child.close()
    if not parent.poll(30):
        process.terminate()
        process.join()
        raise RuntimeError("Search worker failed to initialize.")
    ready = parent.recv()
    if ready[0] != "ready":
        process.join()
        raise RuntimeError(str(ready))
    setup_seconds = time.perf_counter() - setup_start
    start = time.perf_counter()
    parent.send("go")
    forced = False
    message = None
    # Reserve 0.1 seconds for receiving/returning a result.
    while time.perf_counter() - start < limit - 0.1:
        remaining = limit - 0.1 - (time.perf_counter() - start)
        if parent.poll(min(0.01, max(0, remaining))):
            message = parent.recv()
            break
    if message is None:
        forced = True
        process.terminate()
        process.join(timeout=0.05)
        if process.is_alive():
            process.kill()
            process.join(timeout=0.05)
        actions = game.actions(state)
        if method == "mcts":
            # Counts represent completed, published simulations.
            index = max(range(len(actions)), key=lambda i: progress[i])
            move, effort = actions[index], int(progress[7])
        else:
            move, effort = actions[int(progress[8])], int(progress[9])
        search_seconds = None
    elif message[0] == "error":
        process.join()
        raise RuntimeError(message[1])
    else:
        _, move, effort, search_seconds = message
    # Selection time includes dispatch, search and result receipt. Startup and
    # process reaping are recorded separately as infrastructure overhead.
    seconds = time.perf_counter() - start
    parent.close()
    process.join(timeout=1)
    if process.is_alive():
        process.kill()
        process.join()
    if move not in game.actions(state):
        raise RuntimeError("Agent returned an illegal move.")
    return dict(move=move, effort=effort, seconds=seconds,
        search_seconds=search_seconds, setup_seconds=setup_seconds,
        forced_stop=forced, root_visits=list(progress[:len(game.actions(state))])
        if method == "mcts" else None)


def play_match(first_method, limit, seed):
    game = ConnectFour(h=6, v=7, k=4)
    state = game.initial
    methods = {"X": first_method,
               "O": "mcts" if first_method == "alpha_beta" else "alpha_beta"}
    rng = random.Random(seed)
    records = []
    while not game.terminal_test(state):
        player = state.to_move
        method = methods[player]
        move_seed = rng.randrange(2**32) if method == "mcts" else None
        record = choose_move(method, state, game, limit, move_seed)
        record.update(turn=len(records)+1, player=player, method=method,
                      mcts_seed=move_seed)
        records.append(record)
        print(f"Turn {record['turn']}: {method}, {record['move']}, "
              f"{record['seconds']:.6f}s, effort={record['effort']}", flush=True)
        if record["seconds"] > limit or record["forced_stop"]:
            # Preserve diagnostic data but never silently accept an interrupted
            # or late search as a compliant official game.
            return dict(first_method=first_method, seed=seed, winner=None,
                        moves=records, valid=False)
        state = game.result(state, record["move"])
    result = game.utility(state, "X")
    winner = methods["X"] if result == 1 else methods["O"] if result == -1 else "draw"
    print("Winner:", winner, flush=True)
    return dict(first_method=first_method, seed=seed, winner=winner,
                moves=records, valid=True)


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2))
    temporary.replace(path)


def summarize(games, folder):
    valid = [g for g in games if g["valid"]]
    rows = []
    for starter in ["overall", "alpha_beta", "mcts"]:
        subset = valid if starter == "overall" else [g for g in valid if g["first_method"] == starter]
        rows.append(dict(starter=starter, games=len(subset),
            alpha_beta_wins=sum(g["winner"] == "alpha_beta" for g in subset),
            mcts_wins=sum(g["winner"] == "mcts" for g in subset),
            draws=sum(g["winner"] == "draw" for g in subset)))
    effort = []
    for method in ["alpha_beta", "mcts"]:
        moves = [m for g in valid for m in g["moves"] if m["method"] == method]
        if moves:
            effort.append(dict(method=method, moves=len(moves),
                mean_move_seconds=statistics.mean(m["seconds"] for m in moves),
                max_move_seconds=max(m["seconds"] for m in moves),
                mean_search_effort=statistics.mean(m["effort"] for m in moves),
                effort_unit="completed_depth" if method == "alpha_beta" else "simulations"))
    summary = dict(outcomes=rows, performance=effort)
    save_json(folder / "summary.json", summary)
    for name, data in [("outcomes", rows), ("performance", effort),
                       ("moves", [dict(game_number=g["game_number"], **m) for g in games for m in g["moves"]])]:
        if data:
            with (folder / (name + ".csv")).open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=list(data[0]))
                writer.writeheader()
                writer.writerows(data)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=30)
    parser.add_argument("--time-limit", type=float, default=15)
    parser.add_argument("--base-seed", type=int, default=1000)
    parser.add_argument("--output", type=Path, default=Path("results/official"))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.time_limit < 1 or args.games < 1:
        parser.error("Use a time limit of at least 1 second and a positive game count.")
    if args.check:
        game = ConnectFour(h=6, v=7, k=4)
        assert len(game.actions(game.initial)) == 7
        assert evaluate_board(game.initial, game, "X") == 0
        for method in ["alpha_beta", "mcts"]:
            result = choose_move(method, game.initial, game, args.time_limit, 42)
            print(method, json.dumps(result))
            assert not result["forced_stop"] and result["seconds"] <= args.time_limit
        return
    import aima.games as framework
    config = dict(version=VERSION, games=args.games, time_limit=args.time_limit,
        base_seed=args.base_seed, python=sys.version, machine=platform.platform(),
        processor=platform.processor(), program_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        aima_games_sha256=hashlib.sha256(Path(framework.__file__).read_bytes()).hexdigest())
    path = args.output / "experiment.json"
    if path.exists():
        payload = json.loads(path.read_text())
        if payload["config"] != config:
            raise RuntimeError("Configuration changed. Use a different output folder.")
    else:
        payload = dict(config=config, games=[])
    games = payload["games"]
    for index, g in enumerate(games):
        if (not g["valid"] or g["game_number"] != index+1
            or g["seed"] != args.base_seed+index
            or g["first_method"] != ("alpha_beta" if index%2 == 0 else "mcts")
            or any(m["seconds"] > args.time_limit or m["forced_stop"] for m in g["moves"])):
            raise RuntimeError("Saved experiment contains an invalid game; archive it and use a new output folder.")
    for index in range(len(games), args.games):
        print(f"Game {index+1}/{args.games}", flush=True)
        g = play_match("alpha_beta" if index%2 == 0 else "mcts", args.time_limit, args.base_seed+index)
        g["game_number"] = index+1
        games.append(g)
        save_json(path, payload)
        if not g["valid"]:
            raise RuntimeError("Timing validation failed. Diagnostic game saved; do not count it as an official result.")
        summarize(games, args.output)
    print("Completed and saved all requested games.")


if __name__ == "__main__":
    mp.freeze_support()
    main()
