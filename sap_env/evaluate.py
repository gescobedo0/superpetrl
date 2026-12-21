"""
Compare bots in the Super Auto Pets environment.

Bots are "random", "scripted", the path of a checkpoint, or the name of a model
trained with sap_dqn.py ("classic", "attention" or "double"), which stands for
all of its seeds. Models that have not been trained are skipped:

    python evaluate.py
    python evaluate.py scripted classic attention
    python evaluate.py random scripted checkpoints/dqn_step_500000.pt --games 200

By default, opponents are the environment's generated teams. Use --opponent to
face the teams that another bot builds instead, for example another model:

    python evaluate.py new_model.pt --opponent old_model.pt

Every bot meets the same opponents: they only depend on the game number, the
turn and --seed, not on how the bot plays.
"""
import argparse
import glob
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool

import numpy as np
import torch

# Use the engine of this repository, even if another version is installed
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from sapai import Team
from sapai.pets import Pet
from networks import load_network
from sap_dqn import CHECKPOINT_DIR, MODELS as TRAINED_MODELS, select_action
from sap_env import SuperAutoPetsEnv


# ----------------------------------------------------------------------
# 1. Bots: called with (env, obs, mask), return a legal action
# ----------------------------------------------------------------------
def random_bot(env, obs, mask):
    return int(np.random.choice(np.flatnonzero(mask)))


def scripted_bot(env, obs, mask):
    """
    Simple baseline that always spends its gold: buy matching pets, then the pets
    with the highest stats, replace weak pets, buy food and roll with the rest.
    """
    legal = np.flatnonzero(mask)
    team = [slot.obj for slot in env.player.team.slots]
    shop = env._get_shop_pet_slots()

    def stats(pet):
        return pet._attack + pet._health

    # Buy a pet, preferring merges and then the highest stats
    buys = [a for a in legal if env.BUY_PET_START <= a < env.BUY_PET_END]
    if buys:
        def value(a):
            shop_idx, team_idx = divmod(a - env.BUY_PET_START, env.TEAM_SIZE)
            return not env._is_empty_pet(team[team_idx]), stats(shop[shop_idx].obj)

        return int(max(buys, key=value))

    if env.player.gold >= 3:
        # Make room if the shop has something clearly better than a level 1 pet
        weak = [
            (stats(pet), i)
            for i, pet in enumerate(team)
            if not env._is_empty_pet(pet) and pet.level == 1
        ]
        offers = [
            stats(slot.obj)
            for slot in shop
            if slot is not None and not env._is_empty_pet(slot.obj)
        ]
        if weak and offers and max(offers) > min(weak)[0] + 2:
            return env.SELL_START + min(weak)[1]

        foods = [a for a in legal if env.BUY_FOOD_START <= a < env.BUY_FOOD_END]
        if foods:
            return int(random.choice(foods))

    return env.ROLL if mask[env.ROLL] else env.END_TURN


def load_model_bot(path, env):
    """Loads a checkpoint and always plays its best legal action."""
    q_net = load_network(path)
    expected = type(q_net).from_env(env).config
    sizes = ("d_model", "num_heads", "num_layers", "hidden_dim")  # Free to choose
    for name, value in q_net.config.items():
        if name not in sizes and value != expected[name]:
            raise ValueError(
                f"{path} was trained for {name}={value}, but the environment "
                f"has {name}={expected[name]}"
            )
    device = torch.device("cpu")
    return lambda env, obs, mask: select_action(q_net, obs, mask, 0.0, device)


BOTS = {"random": random_bot, "scripted": scripted_bot}
MODELS = [*TRAINED_MODELS, "finetuned"]  # The last one is made with finetune.py


def find_trained(model):
    """Returns the last checkpoint of every seed of a model, or an empty list."""

    def step(path):
        name = os.path.basename(path)
        match = re.fullmatch(r"dqn_step_(\d+)\.pt", name)
        if match:
            return int(match.group(1))
        return float("inf") if name == "dqn_final.pt" else -1

    found = []
    for folder in sorted(glob.glob(os.path.join(glob.escape(CHECKPOINT_DIR), model, "seed_*"))):
        paths = glob.glob(os.path.join(glob.escape(folder), "dqn_*.pt"))
        if paths:
            found.append(max(paths, key=step))
    return found


def find_bots(names):
    """Replaces model names by their checkpoints and leaves out missing ones."""
    bots = []
    for name in names:
        if name in BOTS or os.path.isfile(name):
            bots.append(name)
        elif name in MODELS:
            trained = find_trained(name)
            if not trained:
                print(f"Skipping {name}: not trained yet", file=sys.stderr)
            bots += trained
        else:
            print(f"Skipping {name}: file not found", file=sys.stderr)
    return list(dict.fromkeys(bots))  # Remove duplicates


def make_bot(name, env):
    return BOTS[name] if name in BOTS else load_model_bot(name, env)


# ----------------------------------------------------------------------
# 2. Environment with reproducible opponents
# ----------------------------------------------------------------------
class EvalEnv(SuperAutoPetsEnv):
    """opponents: {turn: [team, ...]} with teams as lists of pet states, or None."""

    def __init__(self, opponents=None):
        super().__init__()
        self.record_snapshots = False
        self.opponents = opponents
        self.game_seed = 0

    def _get_opponent_team(self):
        # Separate random stream, so that the bot's actions don't change it
        outer_state = random.getstate()
        random.seed(f"{self.game_seed}-{self.player.turn}")
        try:
            if self.opponents is None:
                return super()._get_opponent_team()
            # Few games last long, so fall back to the latest turn with teams
            turn = max(
                (t for t in self.opponents if t <= self.player.turn),
                default=min(self.opponents),
            )
            team = random.choice(self.opponents[turn])
            return Team([Pet.from_state(state) for state in team])
        finally:
            random.setstate(outer_state)


# ----------------------------------------------------------------------
# 3. Play games and record what happens in every turn
# ----------------------------------------------------------------------
def action_kind(env, action):
    """Names an action. Must be called before the action is taken."""
    team = [slot.obj for slot in env.player.team.slots]
    if action == env.END_TURN:
        return "end"
    if action == env.ROLL:
        return "rolls"
    if action < env.BUY_PET_END:
        target = team[(action - env.BUY_PET_START) % env.TEAM_SIZE]
        return "pets_bought" if env._is_empty_pet(target) else "merges"
    if action < env.BUY_FOOD_END:
        return "food_bought"
    if action < env.SELL_END:
        return "pets_sold"
    if action < env.FREEZE_END:
        return "freezes"
    src, dst = env.move_pairs[action - env.MOVE_START]
    return "merges" if env._can_merge(team[src], team[dst]) else "moves"


def play_game(env, bot, seed, keep_teams=False):
    env.game_seed = seed
    obs, _ = env.reset(seed=seed)
    env.record_snapshots = keep_teams
    errors_before = env.battle_errors
    turns, teams = [], []
    actions = Counter()
    done = False
    while not done:
        mask = env.action_masks()
        action = bot(env, obs, mask)
        kind = action_kind(env, action)
        if kind != "end":
            actions[kind] += 1
            obs, _, terminated, truncated, info = env.step(action)
        else:
            pets = [s.obj for s in env.player.team.slots if not env._is_empty_pet(s.obj)]
            turn = {
                "turn": env.player.turn,
                "gold_wasted": env.player.gold,
                "hit_free_limit": env.free_actions_this_turn
                >= env.MAX_FREE_ACTIONS_PER_TURN,
                "team_size": len(pets),
                "levels": [pet.level for pet in pets],
                "attack": sum(pet.attack for pet in pets),
                "health": sum(pet.health for pet in pets),
                "pets": [pet.name for pet in pets],
                "actions": dict(actions),
            }
            actions.clear()
            obs, _, terminated, truncated, info = env.step(action)
            turn["result"] = env.last_battle_outcome
            turn["survivors"] = env.last_survivors
            turns.append(turn)
            if keep_teams and pets:
                # Recorded by the environment after end-of-turn abilities
                team = env.opponent_pool[turn["turn"]].pop()
                teams.append((turn["turn"], [s.pet.state for s in team if not s.empty]))
        done = terminated or truncated
    return {
        "wins": info["wins"],
        "lives": info["lives"],
        "battle_errors": env.battle_errors - errors_before,
        "turns": turns,
        "teams": teams,
    }


def _play_chunk(job):
    bot_name, seeds, opponents, keep_teams = job
    torch.set_num_threads(1)  # Games already run in parallel
    env = EvalEnv(opponents)
    bot = make_bot(bot_name, env)
    games = []
    for seed in seeds:
        games.append(play_game(env, bot, seed, keep_teams))
    return games


def play_games(bot_name, seeds, opponents=None, workers=1, keep_teams=False):
    seeds = list(seeds)
    workers = max(1, min(workers, len(seeds)))
    jobs = [
        (bot_name, seeds[i::workers], opponents, keep_teams) for i in range(workers)
    ]
    if workers == 1:
        return _play_chunk(jobs[0])
    with Pool(workers) as pool:
        return [game for games in pool.map(_play_chunk, jobs) for game in games]


def collect_opponents(bot_name, seeds, workers=1):
    """Plays a bot against generated teams and returns the teams it built."""
    opponents = defaultdict(list)
    for game in play_games(bot_name, seeds, workers=workers, keep_teams=True):
        for turn, team in game["teams"]:
            opponents[turn].append(team)
    if not opponents:
        raise ValueError(f"{bot_name} never built a team, cannot use it as opponent")
    return dict(opponents)


# ----------------------------------------------------------------------
# 4. Statistics
# ----------------------------------------------------------------------
def mean(values):
    values = list(values)
    return float(np.mean(values)) if values else float("nan")


def summarize(games):
    """Returns {section: {statistic: value}}. Percentages are from 0 to 100."""
    turns = [turn for game in games for turn in game["turns"]]
    fights = [turn for turn in turns if turn["survivors"] is not None]
    won = [turn for turn in fights if turn["result"] == "win"]
    lost = [turn for turn in fights if turn["result"] == "loss"]
    wins = [game["wins"] for game in games]

    def percent(condition, rows):
        return 100 * mean(condition(row) for row in rows)

    def battles_won(first, last):
        rows = [turn for turn in turns if first <= turn["turn"] <= last]
        return percent(lambda turn: turn["result"] == "win", rows)

    def per_turn(kind):
        return mean(turn["actions"].get(kind, 0) for turn in turns)

    return {
        "Results": {
            "Games": len(games),
            "Wins per game": mean(wins),
            "  standard error": float(np.std(wins, ddof=1) / len(wins) ** 0.5)
            if len(wins) > 1
            else float("nan"),
            "Reached 10 wins %": percent(lambda game: game["wins"] >= 10, games),
            "Lives left": mean(game["lives"] for game in games),
            "Turns per game": mean(len(game["turns"]) for game in games),
        },
        "Battles": {
            "Won %": percent(lambda turn: turn["result"] == "win", turns),
            "Drawn %": percent(lambda turn: turn["result"] == "draw", turns),
            "Lost %": percent(lambda turn: turn["result"] == "loss", turns),
            "Won %, turns 1-4": battles_won(1, 4),
            "Won %, turns 5-9": battles_won(5, 9),
            "Won %, turns 10+": battles_won(10, 10**9),
            "Survivors": mean(turn["survivors"][0] for turn in fights),
            "Survivors when winning": mean(turn["survivors"][0] for turn in won),
            "Enemy survivors when losing": mean(turn["survivors"][1] for turn in lost),
            "Crashed battles": sum(game["battle_errors"] for game in games),
        },
        "Shopping, per turn": {
            "Gold wasted": mean(turn["gold_wasted"] for turn in turns),
            "Turns wasting 3+ gold %": percent(
                lambda turn: turn["gold_wasted"] >= 3, turns
            ),
            "Pets bought": per_turn("pets_bought"),
            "Merges": per_turn("merges"),
            "Food bought": per_turn("food_bought"),
            "Pets sold": per_turn("pets_sold"),
            "Rolls": per_turn("rolls"),
            "Freezes": per_turn("freezes"),
            "Moves": per_turn("moves"),
            "Hit free action limit %": percent(
                lambda turn: turn["hit_free_limit"], turns
            ),
        },
        "Team at end of shopping": {
            "Pets": mean(turn["team_size"] for turn in turns),
            "Pet level": mean(level for turn in turns for level in turn["levels"]),
            "Level 3 pets, last turn": mean(
                game["turns"][-1]["levels"].count(3) for game in games
            ),
            "Total attack, last turn": mean(
                game["turns"][-1]["attack"] for game in games
            ),
            "Total health, last turn": mean(
                game["turns"][-1]["health"] for game in games
            ),
        },
    }


def favorite_pets(games, n=5):
    """Pets most often on the team, with the percentage of turns they were on it."""
    turns = [turn for game in games for turn in game["turns"]]
    counts = Counter(name for turn in turns for name in set(turn["pets"]))
    # Break ties by name to keep the output reproducible
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:n]
    return {re.sub(r"^pet-", "", name): 100 * c / len(turns) for name, c in ranked}


def format_report(summaries, favorites):
    """summaries and favorites are dictionaries with bot labels as keys."""
    labels = list(summaries)
    width = max(12, *(len(label) + 2 for label in labels))
    lines = [" " * 30 + "".join(f"{label:>{width}}" for label in labels)]
    for section, rows in summaries[labels[0]].items():
        lines += ["", section]
        for name in rows:
            cells = ""
            for label in labels:
                value = summaries[label][section][name]
                text = str(value) if isinstance(value, int) else f"{value:.2f}"
                cells += f"{'-' if text == 'nan' else text:>{width}}"
            lines.append(f"  {name:<28}{cells}")
    lines += ["", "Favorite pets (% of turns on the team)"]
    for label in labels:
        pets = ", ".join(f"{name} {p:.0f}%" for name, p in favorites[label].items())
        lines.append(f"  {label}: {pets}")
    return "\n".join(lines)


# ----------------------------------------------------------------------
# 5. Command line
# ----------------------------------------------------------------------
def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "bots",
        nargs="*",
        default=["random", "scripted", *MODELS],
        help="bots, model names or checkpoint paths (default: everything available)",
    )
    parser.add_argument("--games", type=int, default=100, help="games per bot")
    parser.add_argument(
        "--opponent",
        default="generated",
        help='"generated" (default), or a bot whose teams are used as opponents',
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, min(8, (os.cpu_count() or 2) // 2)),
        help="parallel processes (default: half of the CPU threads, at most 8)",
    )
    parser.add_argument("--json", metavar="PATH", help="also save the statistics")
    args = parser.parse_args(argv)

    if args.games < 1:
        parser.error("--games must be at least 1")
    if "generated" in args.bots:
        parser.error('"generated" can only be used as --opponent')
    args.bots = find_bots(args.bots)
    if not args.bots:
        parser.error("none of the bots are available")
    if args.opponent != "generated":
        opponents = find_bots([args.opponent])
        if not opponents:
            parser.error(f'opponent "{args.opponent}" is not available')
        if len(opponents) > 1:
            parser.error(
                f"{args.opponent} has several seeds, choose one as opponent:\n  "
                + "\n  ".join(opponents)
            )
        args.opponent = opponents[0]
    return args


def bot_labels(bots):
    """Short and unique names for the report."""

    def label(bot, folders):
        if bot in BOTS:
            return bot
        parts = os.path.splitext(os.path.abspath(bot))[0].split(os.sep)
        model, seed, name = (["", ""] + parts)[-3:]
        if model in MODELS and seed.startswith("seed_"):
            # Trained with sap_dqn.py: "classic_s42" or "classic_s42_step_50000"
            name = re.sub(r"^dqn_", "", name)
            name = re.sub(r"^final", "", name)
            return "_".join(filter(None, [model, seed.replace("seed_", "s"), name]))
        return "/".join(parts[-1 - folders :])

    # Add parent folders until all names are different
    for folders in range(10):
        labels = [label(bot, folders) for bot in bots]
        if len(set(labels)) == len(bots):
            return labels
    return bots


OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "evaluate_outputs")


def safe_filename(text: str) -> str:
    """Replaces characters that are invalid in filenames."""
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", text).strip("_")


def build_output_path(args, labels) -> str:
    """Builds a filename inside evaluate_outputs/ based on the evaluation inputs."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    opp_label = (
        "generated" if args.opponent == "generated" else bot_labels([args.opponent])[0]
    )
    parts = [
        "_".join(labels),
        f"opp-{opp_label}",
        f"g{args.games}",
        f"seed{args.seed}",
    ]
    filename = safe_filename("_".join(parts)) + ".txt"
    return os.path.join(OUTPUT_DIR, filename)


def main(argv=None):
    args = parse_args(argv)
    seeds = [args.seed * 1_000_000 + i for i in range(args.games)]

    opponents = None
    if args.opponent != "generated":
        print(f"Collecting teams of {args.opponent}...", file=sys.stderr)
        # Different games than the evaluated ones
        opponents = collect_opponents(
            args.opponent, [seed + 500_000 for seed in seeds], args.workers
        )

    labels = bot_labels(args.bots)
    summaries, favorites = {}, {}
    for bot, label in zip(args.bots, labels):
        print(f"Playing {args.games} games with {bot}...", file=sys.stderr)
        games = play_games(bot, seeds, opponents, args.workers)
        summaries[label] = summarize(games)
        favorites[label] = favorite_pets(games)

    report = (
        f"Opponents: {args.opponent}, seed: {args.seed}\n\n"
        + format_report(summaries, favorites)
    )
    print(f"\n{report}")

    out_path = build_output_path(args, labels)
    with open(out_path, "w") as f:
        f.write(report + "\n")
    print(f"\nSaved evaluation output to {out_path}", file=sys.stderr)

    if args.json:
        result = {
            "opponent": args.opponent,
            "seed": args.seed,
            "bots": {
                label: {**summaries[label], "Favorite pets": favorites[label]}
                for label in summaries
            },
        }
        with open(args.json, "w") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()