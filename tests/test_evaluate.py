import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

import torch

from sapai import Player, Shop, Team

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sap_env"))

from networks import QNetwork  # noqa: E402

try:
    import evaluate
except ModuleNotFoundError as e:
    if e.name != "gymnasium":
        raise
    evaluate = None


@unittest.skipIf(evaluate is None, "gymnasium is not installed")
class TestEvaluate(unittest.TestCase):
    def save_model(self, folder, obs_dim=None):
        env = evaluate.EvalEnv()
        path = os.path.join(folder, "model.pt")
        ### Hidden size differs from the default to check that it is detected
        net = QNetwork(obs_dim or env.obs_dim, env.action_space.n, 16)
        torch.save(net.state_dict(), path)
        return path

    def test_bots_only_take_legal_actions(self):
        with tempfile.TemporaryDirectory() as folder:
            for name in ["random", "scripted", self.save_model(folder)]:
                env = evaluate.EvalEnv()
                bot = evaluate.make_bot(name, env)

                def checked(env, obs, mask):
                    action = bot(env, obs, mask)
                    self.assertTrue(mask[action])
                    return action

                evaluate.play_game(env, checked, 0)

    def test_wrong_model_size(self):
        with tempfile.TemporaryDirectory() as folder:
            path = self.save_model(folder, obs_dim=10)
            with self.assertRaises(ValueError):
                evaluate.make_bot(path, evaluate.EvalEnv())

    def test_same_opponents_for_all_bots(self):
        seen = []
        for name in ["random", "scripted"]:
            env = evaluate.EvalEnv()
            teams = {}
            original = env._get_opponent_team

            def record():
                team = original()
                teams[env.player.turn] = str(team)
                return team

            env._get_opponent_team = record
            evaluate.play_game(env, evaluate.BOTS[name], 3)
            seen.append(teams)
        shared = seen[0].keys() & seen[1].keys()
        self.assertGreater(len(shared), 3)
        for turn in shared:
            self.assertEqual(seen[0][turn], seen[1][turn])

    def test_games_are_reproducible(self):
        games = [evaluate.play_games("random", [5]) for _ in range(2)]
        self.assertEqual(games[0], games[1])

    def test_recorded_turn(self):
        env = evaluate.EvalEnv()
        env.max_turns = 1
        original_reset = env.reset

        def reset(seed):
            original_reset(seed=seed)
            env.player = Player(team=Team(["dragon", "giraffe"]), shop=Shop(["fish"]))
            env.player.gold = 7
            env.opponent_team = Team(["fish"])
            return env._get_obs(), {}

        env.reset = reset
        plan = iter([env.ROLL, env.FREEZE_START, env.END_TURN])
        game = evaluate.play_game(env, lambda *args: next(plan), 0, keep_teams=True)
        (turn,) = game["turns"]
        self.assertEqual(turn["gold_wasted"], 6)
        self.assertEqual(turn["actions"], {"rolls": 1, "freezes": 1})
        self.assertEqual((turn["result"], turn["survivors"]), ("win", (2, 0)))
        self.assertEqual(turn["team_size"], 2)
        ### The stored team includes the end-of-turn buff of the giraffe
        ((number, team),) = game["teams"]
        self.assertEqual(number, 1)
        self.assertEqual(team[0]["attack"], Team(["dragon"])[0].pet.attack + 1)

    def test_summary(self):
        def turn(number, gold, result, survivors, **actions):
            return {
                "turn": number,
                "gold_wasted": gold,
                "hit_free_limit": False,
                "team_size": 1,
                "levels": [3],
                "attack": 4,
                "health": 5,
                "pets": ["pet-ant"],
                "actions": actions,
                "result": result,
                "survivors": survivors,
            }

        games = [
            {
                "wins": 10,
                "lives": 4,
                "battle_errors": 1,
                "turns": [
                    turn(1, 4, "win", (3, 0), rolls=2),
                    turn(5, 0, "loss", (0, 2)),
                    turn(10, 2, "draw", None),
                ],
            },
            {"wins": 0, "lives": 0, "battle_errors": 0, "turns": [turn(1, 2, "loss", (0, 4))]},
        ]
        result = evaluate.summarize(games)
        self.assertEqual(result["Results"]["Wins per game"], 5)
        self.assertEqual(result["Results"]["Reached 10 wins %"], 50)
        self.assertEqual(result["Battles"]["Won %"], 25)
        self.assertEqual(result["Battles"]["Won %, turns 1-4"], 50)
        self.assertEqual(result["Battles"]["Survivors"], 1)
        self.assertEqual(result["Battles"]["Survivors when winning"], 3)
        self.assertEqual(result["Battles"]["Enemy survivors when losing"], 3)
        self.assertEqual(result["Battles"]["Crashed battles"], 1)
        self.assertEqual(result["Shopping, per turn"]["Gold wasted"], 2)
        self.assertEqual(result["Shopping, per turn"]["Turns wasting 3+ gold %"], 25)
        self.assertEqual(result["Shopping, per turn"]["Rolls"], 0.5)
        self.assertEqual(evaluate.favorite_pets(games), {"ant": 100})

    def test_old_and_missing_checkpoints(self):
        with tempfile.TemporaryDirectory() as folder:
            for path in [
                "classic/seed_1/dqn_step_50000.pt",
                "classic/seed_1/dqn_step_100000.pt",
                "classic/seed_2/dqn_step_50000.pt",
                "classic/seed_2/dqn_final.pt",
            ]:
                path = os.path.join(folder, path)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                open(path, "w").close()
            with mock.patch.object(evaluate, "CHECKPOINT_DIR", folder):
                with contextlib.redirect_stderr(io.StringIO()) as stderr:
                    args = evaluate.parse_args([])
                    ### An opponent or only missing bots cannot be skipped
                    for bad in [["attention"], ["random", "--opponent", "attention"]]:
                        with self.assertRaises(SystemExit):
                            evaluate.parse_args(bad)
            self.assertEqual(
                evaluate.bot_labels(args.bots),
                ["random", "scripted", "classic_s1_step_100000", "classic_s2"],
            )
            self.assertIn("Skipping attention", stderr.getvalue())

    def test_labels_of_files_with_the_same_name(self):
        paths = [os.path.join("runs", folder, "dqn_final.pt") for folder in "ab"]
        self.assertEqual(
            evaluate.bot_labels(["random", *paths]),
            ["random", "a/dqn_final", "b/dqn_final"],
        )
        self.assertEqual(evaluate.bot_labels(paths[:1]), ["dqn_final"])

    def test_command_line(self):
        with tempfile.TemporaryDirectory() as folder:
            model = self.save_model(folder)
            output = os.path.join(folder, "result.json")
            args = ["scripted", model, "--games", "2", "--workers", "1"]
            args += ["--opponent", "scripted", "--json", output]
            with contextlib.redirect_stdout(io.StringIO()) as stdout:
                with contextlib.redirect_stderr(io.StringIO()):
                    with mock.patch.object(evaluate, "OUTPUT_DIR", folder):
                        evaluate.main(args)
            self.assertIn("Gold wasted", stdout.getvalue())
            with open(output) as f:
                self.assertEqual(list(json.load(f)["bots"]), ["scripted", "model"])


if __name__ == "__main__":
    unittest.main()
