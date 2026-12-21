"""
Continue the training of a model in live matches:

    python finetune.py --hours 8

Starts from the trained attention model and keeps its algorithm (masked DQN), but
plays whole matches against a mix of opponents: the scripted bot, itself, its
own earlier versions and the other trained models.

The model regularly plays test matches against the scripted bot and the model it
started from. The best version so far is always kept as dqn_final.pt, so training
can be stopped at any time with Ctrl+C. Results are in progress.csv.

Checkpoints are saved in checkpoints/finetuned/seed_<seed>, and the other scripts
know the model as "finetuned".
"""
import argparse
import copy
import csv
import glob
import os
import random
import sys
import time
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

import evaluate  # Also makes sure that the engine of this repository is used
from match import Match, Seat, play_matches
from networks import load_network, save_network
from sap_dqn import MaskedReplayBuffer, run_dir, select_action, td_targets

MATCH_REWARD = 5.0  # Same size as for a finished run in the environment
TEST_SEED = 900_000_000  # Far away from the seeds of match.py


def network_bot(q_net, device):
    return lambda env, obs, mask: select_action(q_net, obs, mask, 0.0, device)


class League:
    """Chooses the opponent of every match."""

    SHARES = {"earlier": 0.35, "scripted": 0.25, "self": 0.2, "attention": 0.12, "classic": 0.08}

    def __init__(self, q_net, device, start):
        env = Seat()
        cpu = torch.device("cpu")
        # Attention checkpoints from before it was fully trained, for variety
        folder = glob.escape(os.path.dirname(os.path.abspath(start)))
        old = [
            path
            for path in sorted(glob.glob(os.path.join(folder, "dqn_step_*.pt")))
            if not path.endswith("dqn_step_50000.pt") and not os.path.samefile(path, start)
        ]
        self.cpu = cpu
        self.groups = {
            "earlier": deque(maxlen=6),
            "scripted": [evaluate.scripted_bot],
            "self": [network_bot(q_net, device)],
            "attention": [evaluate.make_bot(path, env) for path in old],
            "classic": [
                evaluate.make_bot(path, env) for path in evaluate.find_trained("classic")
            ],
        }
        self.start = evaluate.make_bot(start, env)  # Never leaves the league

    def add_version(self, q_net):
        self.groups["earlier"].append(
            network_bot(copy.deepcopy(q_net).to(self.cpu).eval(), self.cpu)
        )

    def choose(self):
        names = [name for name in self.SHARES if name == "earlier" or self.groups[name]]
        name = random.choices(names, [self.SHARES[n] for n in names])[0]
        bots = list(self.groups[name])
        if name == "earlier":
            bots.append(self.start)
        return name, random.choice(bots)


class MatchTraining:
    """Plays matches one action at a time, from the view of the learning player."""

    def __init__(self, league):
        self.league = league
        self.seats = [Seat(), Seat()]
        self.results = deque(maxlen=200)  # 1 for a won match, 0.5 for a draw
        self.new_match()

    def new_match(self):
        self.match = Match(seats=self.seats)
        self.opponent, self.bot = self.league.choose()

    def view(self):
        return self.seats[0]._get_obs(), self.seats[0].action_masks()

    def step(self, action):
        """Returns the reward and whether the match is over."""
        seat, match = self.seats[0], self.match
        if action != seat.END_TURN:
            _, reward, _, _, _ = seat.step(action)
            return reward, False
        match.let_bot_shop(1, self.bot)
        reward = match.fight()["rewards"][0]
        if match.finished:
            score = {0: 1.0, 1: 0.0, 2: 0.5}[match.winner]
            self.results.append(score)
            reward += MATCH_REWARD * (2 * score - 1)
        return reward, match.finished


def test_model(path, opponents, matches, workers):
    """Returns the share of matches won against every opponent. Draws count half."""
    scores = {}
    for name, opponent in opponents.items():
        seeds = range(TEST_SEED, TEST_SEED + matches)
        results = play_matches([path, opponent], seeds, workers=workers)
        scores[name] = float(np.mean([{0: 1.0, 1: 0.0, 2: 0.5}[r["winner"]] for r in results]))
    return scores


def finetune(
    start,
    save_dir,
    hours=8.0,
    max_steps=None,
    seed=42,
    batch_size=128,
    buffer_size=100_000,
    learning_starts=10_000,
    train_freq=4,
    target_update_freq=2_000,
    gamma=0.99,
    lr_start=5e-5,
    lr_end=1e-5,
    eps_start=0.10,
    eps_end=0.02,
    test_freq=25_000,
    test_matches=100,
    workers=4,
):
    began = time.monotonic()
    os.makedirs(save_dir, exist_ok=True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)  # More are not faster for networks this small

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Fine-tuning {start} on device: {device}")

    # Only fine-tune networks that fit the environment
    evaluate.load_model_bot(start, Seat())
    q_net = load_network(start).to(device).train()
    target_net = copy.deepcopy(q_net).eval()
    optimizer = optim.Adam(q_net.parameters(), lr=lr_start)
    loss_fn = nn.SmoothL1Loss()

    training = MatchTraining(League(q_net, device, start))
    obs, mask = training.view()
    buffer = MaskedReplayBuffer(buffer_size, len(obs), len(mask))
    losses = deque(maxlen=500)

    final_path = os.path.join(save_dir, "dqn_final.pt")
    log_path = os.path.join(save_dir, "progress.csv")
    opponents = {"scripted": "scripted", "original": start}
    best = -1.0
    test_time = 0.0

    def hours_used():
        return (time.monotonic() - began) / 3600

    def run_test(step):
        nonlocal best, test_time
        test_began = time.monotonic()
        path = os.path.join(save_dir, f"dqn_step_{step}.pt")
        save_network(q_net, path)
        scores = test_model(path, opponents, test_matches, workers)
        score = sum(scores.values()) / len(scores)
        is_best = score > best
        if is_best:
            best = score
            save_network(q_net, final_path)
        with open(log_path, "a" if step else "w", newline="") as f:
            writer = csv.writer(f)
            if not step:
                writer.writerow(["step", "hours", *(f"won_vs_{n}" for n in scores), "best"])
            writer.writerow([step, f"{hours_used():.3f}", *scores.values(), is_best])
        test_time = time.monotonic() - test_began
        print(
            f"Test at step {step:>7d} | {hours_used():.2f} h | "
            + " | ".join(f"{100 * s:.0f}% vs {name}" for name, s in scores.items())
            + (" | best so far" if is_best else ""),
            flush=True,
        )

    step = 0
    try:
        run_test(0)  # The model must beat its starting point to replace it
        while max_steps is None or step < max_steps:
            # Leave enough time for the last test
            if hours_used() + test_time / 3600 >= hours:
                break
            step += 1
            progress = hours_used() / hours
            if max_steps is not None:
                progress = max(progress, step / max_steps)
            epsilon = eps_start + (eps_end - eps_start) * progress

            action = select_action(q_net, obs, mask, epsilon, device)
            reward, done = training.step(action)
            next_obs, next_mask = training.view()
            buffer.add(obs, action, reward, next_obs, done, next_mask)
            if done:
                training.new_match()
                next_obs, next_mask = training.view()
            obs, mask = next_obs, next_mask

            if step >= learning_starts and step % train_freq == 0 and buffer.size >= batch_size:
                b_obs, b_act, b_rew, b_next_obs, b_done, b_next_mask = buffer.sample(
                    batch_size, device
                )
                q_values = q_net(b_obs).gather(1, b_act.unsqueeze(1)).squeeze(1)
                targets = td_targets(
                    q_net, target_net, b_rew, b_next_obs, b_done, b_next_mask, gamma, False
                )
                loss = loss_fn(q_values, targets)
                optimizer.param_groups[0]["lr"] = lr_start + (lr_end - lr_start) * progress
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(q_net.parameters(), max_norm=10.0)
                optimizer.step()
                losses.append(loss.item())

            if step % target_update_freq == 0:
                target_net.load_state_dict(q_net.state_dict())

            if step % 5_000 == 0:
                won = 100 * np.mean(training.results) if training.results else 0.0
                print(
                    f"Step {step:>7d} | {hours_used():.2f} h | "
                    f"won {won:.0f}% of the last {len(training.results)} training matches | "
                    f"loss {np.mean(losses) if losses else 0.0:.4f} | eps {epsilon:.3f}",
                    flush=True,
                )
            if step % test_freq == 0:
                training.league.add_version(q_net)
                run_test(step)
        if step % test_freq:
            run_test(step)
    except KeyboardInterrupt:
        print("Stopped early")
    print(f"The best version is in {final_path}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--hours", type=float, default=8.0, help="time budget, tests included")
    parser.add_argument("--start", help="checkpoint (default: the trained attention model)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-matches", type=int, default=100, help="per opponent")
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, min(8, (os.cpu_count() or 2) // 2)),
        help="processes for test matches",
    )
    parser.add_argument("--save-dir", help="default: checkpoints/finetuned/seed_<seed>")
    parser.add_argument("--overwrite", action="store_true", help="replace an earlier run")
    args = parser.parse_args(argv)
    if args.hours <= 0 or args.test_matches < 1:
        parser.error("--hours and --test-matches must be positive")

    start = args.start
    if start is None:
        trained = evaluate.find_trained("attention")
        if not trained:
            parser.error("there is no trained attention model, use --start")
        start = trained[0]
    elif not os.path.isfile(start):
        parser.error(f"{start} does not exist")

    save_dir = args.save_dir or run_dir("finetuned", args.seed)
    if glob.glob(os.path.join(glob.escape(save_dir), "*.pt")) and not args.overwrite:
        parser.error(f"{save_dir} already has checkpoints, use --overwrite or --seed")
    if os.path.abspath(save_dir) == os.path.dirname(os.path.abspath(start)):
        parser.error("choose another --save-dir, this one has the starting model")
    finetune(
        start,
        save_dir,
        hours=args.hours,
        seed=args.seed,
        test_matches=args.test_matches,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
