"""
Let two bots play a live match against each other:

    python match.py classic attention --matches 100

Unlike evaluate.py, both bots shop at the same time and then fight each other in
every turn. Whoever loses a battle loses a life, and the match ends when one of
them has none left. Bots are named like in evaluate.py.

To play against a bot yourself, see play.py.
"""
import argparse
import copy
import os
import random
import sys
from multiprocessing import Pool

import numpy as np
import torch

import evaluate  # Also makes sure that the engine of this repository is used
from sapai import Team
from sap_env import SuperAutoPetsEnv


class Seat(SuperAutoPetsEnv):
    """One player of a match. Shopping is the same as in the training environment."""

    def __init__(self):
        super().__init__()
        self.record_snapshots = False

    def _get_opponent_team(self):
        return Team([])  # The match brings the opponent

    def _execute_end_turn(self):
        raise RuntimeError("Turns of a match are ended with Match.fight")


class HumanSeat(Seat):
    # These limits only exist to keep an agent from stalling
    MAX_SHOP_ACTIONS_PER_TURN = 10**9
    MAX_FREE_ACTIONS_PER_TURN = 10**9

    def action_masks(self):
        mask = super().action_masks()
        # Food without a target uses the action of slot 0. The environment only
        # allows it if there is a pet in slot 0, but any pet is good enough.
        has_pets = len(self.player.team) > 0
        for i, slot in enumerate(self._get_shop_food_slots()):
            if self.is_untargeted(slot):
                action = self.BUY_FOOD_START + i * self.TEAM_SIZE
                mask[action] = has_pets and self.player.gold >= slot.cost
        return mask

    @staticmethod
    def is_untargeted(slot):
        if slot is None:
            return False
        target = getattr(slot.obj, "effect", {}).get("target", {})
        return target.get("kind") in ("RandomFriend", "EachShopAnimal")


class Match:
    """
    Two seats, numbered 0 and 1. In every turn, both take shopping actions with
    act() or let_bot_shop(), and then fight() plays the battle.
    """

    def __init__(self, lives=10, seats=None):
        self.seats = seats or [Seat(), Seat()]
        for seat in self.seats:
            seat.reset()
            seat.player.lives = lives
        self.finished = False
        self.winner = None  # 0, 1 or 2 for a draw, once finished

    @property
    def turn(self):
        return self.seats[0].player.turn

    def act(self, side, action):
        seat = self.seats[side]
        if self.finished:
            raise ValueError("The match is over")
        if action == seat.END_TURN:
            raise ValueError("Use fight() to end the turn")
        if not (0 <= action < seat.action_space.n and seat.action_masks()[action]):
            raise ValueError("This action is not possible right now")
        seat.step(action)

    def let_bot_shop(self, side, bot):
        seat = self.seats[side]
        while True:
            action = bot(seat, seat._get_obs(), seat.action_masks())
            if action == seat.END_TURN:
                return
            self.act(side, action)

    def fight(self):
        """Ends the turn of both players and returns the battle they fought."""
        if self.finished:
            raise ValueError("The match is over")
        for seat in self.seats:
            seat._end_shopping()
        # Copies, so that players can't see how the other team changes afterwards
        teams = [copy.deepcopy(seat.player.team) for seat in self.seats]
        fight = self.seats[0]._run_battle(*teams)
        fight["rewards"] = [
            seat._apply_battle(fight, teams[1 - side], side)
            for side, seat in enumerate(self.seats)
        ]

        lives = [seat.player.lives for seat in self.seats]
        if min(lives) <= 0 or self.turn >= self.seats[0].max_turns:
            self.finished = True
            self.winner = 2 if lives[0] == lives[1] else int(lives[1] > lives[0])
        else:
            for seat in self.seats:
                seat._start_next_turn()
                seat.shop_actions_this_turn = 0
                seat.free_actions_this_turn = 0
        return fight


# ----------------------------------------------------------------------
# Bots against each other
# ----------------------------------------------------------------------
def play_match(bots, seed, lives=10):
    """Returns the winner (0, 1 or 2 for a draw), lives left and battles won."""
    random.seed(seed)
    np.random.seed(seed)
    match = Match(lives)
    while not match.finished:
        for side, bot in enumerate(bots):
            match.let_bot_shop(side, bot)
        match.fight()
    players = [seat.player for seat in match.seats]
    return {
        "winner": match.winner,
        "lives": [player.lives for player in players],
        "wins": [player.wins for player in players],
        "turns": match.turn,
    }


def _play_chunk(job):
    names, seeds, lives = job
    torch.set_num_threads(1)  # Matches already run in parallel
    env = Seat()
    bots = [evaluate.make_bot(name, env) for name in names]
    return [play_match(bots, seed, lives) for seed in seeds]


def play_matches(names, seeds, lives=10, workers=1):
    seeds = list(seeds)
    workers = max(1, min(workers, len(seeds)))
    jobs = [(names, seeds[i::workers], lives) for i in range(workers)]
    if workers == 1:
        return _play_chunk(jobs[0])
    with Pool(workers) as pool:
        return [match for part in pool.map(_play_chunk, jobs) for match in part]


def format_result(labels, matches):
    n = len(matches)
    share = [sum(match["winner"] == i for match in matches) / n for i in range(3)]
    width = max(12, *(len(label) + 2 for label in labels))
    rows = [
        ("Matches won %", [100 * s for s in share[:2]]),
        ("  standard error", [100 * (s * (1 - s) / n) ** 0.5 for s in share[:2]]),
        ("Battles won per match", np.mean([m["wins"] for m in matches], axis=0)),
        ("Lives left", np.mean([m["lives"] for m in matches], axis=0)),
    ]
    lines = [" " * 24 + "".join(f"{label:>{width}}" for label in labels)]
    for name, values in rows:
        lines.append(f"{name:<24}" + "".join(f"{v:>{width}.2f}" for v in values))
    turns = np.mean([match["turns"] for match in matches])
    lines += ["", f"{n} matches, {100 * share[2]:.0f}% draws, {turns:.1f} turns on average"]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("bots", nargs=2, help="bots, model names or checkpoint paths")
    parser.add_argument("--matches", type=int, default=100)
    parser.add_argument("--lives", type=int, default=10, help="lives of each bot")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) // 2))
    )
    args = parser.parse_args(argv)
    if args.matches < 1 or args.lives < 1:
        parser.error("--matches and --lives must be at least 1")

    bots = []
    for name in args.bots:
        found = evaluate.find_bots([name])
        if len(found) != 1:
            hint = "\n  ".join(["has several seeds, choose one:", *found])
            parser.error(f"{name} {hint if found else 'is not available'}")
        bots += found
    labels = evaluate.bot_labels(bots) if bots[0] != bots[1] else ["first", "second"]

    print(f"Playing {args.matches} matches...", file=sys.stderr)
    seeds = [args.seed * 1_000_000 + i for i in range(args.matches)]
    print(format_result(labels, play_matches(bots, seeds, args.lives, args.workers)))


if __name__ == "__main__":
    main()
