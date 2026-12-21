import csv
import os
import random
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sap_env"))

try:
    import evaluate
    import finetune
    from match import Seat
    from networks import AttentionQNetwork, load_network, save_network
except ModuleNotFoundError as e:
    if e.name != "gymnasium":
        raise
    finetune = None


class FixedLeague:
    def __init__(self, bot):
        self.bot = bot

    def choose(self):
        return "bot", self.bot


@unittest.skipIf(finetune is None, "gymnasium is not installed")
class TestFinetune(unittest.TestCase):
    def setUp(self):
        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)

    def play(self, learner, opponent):
        """Returns the rewards of one match, only counting those of battles."""
        training = finetune.MatchTraining(FixedLeague(opponent))
        rewards, done = [], False
        while not done:
            obs, mask = training.view()
            action = learner(training.seats[0], obs, mask)
            reward, done = training.step(action)
            if action == 0:
                rewards.append(reward)
            else:
                self.assertLessEqual(reward, 0)
        return training, rewards

    def test_rewards(self):
        training, rewards = self.play(evaluate.scripted_bot, evaluate.random_bot)
        self.assertEqual(list(training.results), [1.0])
        self.assertEqual(training.match.winner, 0)
        self.assertGreater(rewards[-1], finetune.MATCH_REWARD)

        training, rewards = self.play(evaluate.random_bot, evaluate.scripted_bot)
        self.assertEqual(list(training.results), [0.0])
        self.assertLess(rewards[-1], -finetune.MATCH_REWARD)
        self.assertTrue(all(abs(reward) <= 1.5 for reward in rewards[:-1]))

    def test_short_run(self):
        with tempfile.TemporaryDirectory() as folder:
            start = os.path.join(folder, "dqn_step_7.pt")
            save_network(AttentionQNetwork.from_env(Seat()), start)
            save_dir = os.path.join(folder, "run")
            finetune.finetune(
                start,
                save_dir,
                max_steps=60,
                batch_size=8,
                buffer_size=50,
                learning_starts=10,
                target_update_freq=20,
                test_freq=40,
                test_matches=1,
                workers=1,
            )
            with open(os.path.join(save_dir, "progress.csv"), newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([row["step"] for row in rows], ["0", "40", "60"])

            ### dqn_final.pt is the best version
            best = [row["step"] for row in rows if row["best"] == "True"][-1]
            final = load_network(os.path.join(save_dir, "dqn_final.pt")).state_dict()
            expected = load_network(os.path.join(save_dir, f"dqn_step_{best}.pt"))
            for name, value in expected.state_dict().items():
                torch.testing.assert_close(final[name], value)

            ### Weights were trained, and the starting model was not changed
            last = load_network(os.path.join(save_dir, "dqn_step_60.pt")).state_dict()
            first = load_network(start).state_dict()
            self.assertFalse(torch.equal(last["sell.weight"], first["sell.weight"]))

            ### Neither the command line nor time limits replace earlier runs
            for args in [["--save-dir", save_dir], ["--save-dir", folder, "--overwrite"]]:
                with self.assertRaises(SystemExit):
                    finetune.main(["--start", start, *args])


if __name__ == "__main__":
    unittest.main()
