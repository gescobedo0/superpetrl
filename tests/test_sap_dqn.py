import os
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sap_env"))

from networks import (  # noqa: E402
    AttentionQNetwork,
    QNetwork,
    load_network,
    save_network,
)

try:
    import sap_dqn
    from sap_env import SuperAutoPetsEnv
except ModuleNotFoundError as e:
    if e.name != "gymnasium":
        raise
    sap_dqn = None


class Constant(torch.nn.Module):
    def __init__(self, values):
        super().__init__()
        self.values = torch.tensor([values])

    def forward(self, x):
        return self.values.clone()


@unittest.skipIf(sap_dqn is None, "gymnasium is not installed")
class TestSapDqn(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.env = SuperAutoPetsEnv()
        self.env.reset(seed=0)

    def test_td_targets(self):
        online = Constant([9.0, 1.0, 2.0])
        target = Constant([9.0, 5.0, 3.0])
        mask = torch.tensor([[False, True, True]])  # Best action is illegal

        def targets(done, double):
            return sap_dqn.td_targets(
                online,
                target,
                torch.tensor([1.0]),
                torch.zeros(1, 1),
                torch.tensor([done]),
                mask,
                0.5,
                double,
            ).item()

        self.assertEqual(targets(0.0, double=False), 1 + 0.5 * 5)
        self.assertEqual(targets(0.0, double=True), 1 + 0.5 * 3)
        self.assertEqual(targets(1.0, double=False), 1)

    def test_attention_matches_environment(self):
        net = AttentionQNetwork.from_env(self.env).eval()
        self.assertEqual(net.obs_dim, self.env.obs_dim)
        q = net(torch.as_tensor(self.env._get_obs())[None])
        self.assertEqual(q.shape, (1, self.env.action_space.n))

    def test_attention_action_order(self):
        """Without the encoder, an action only depends on the slots it involves."""
        env = self.env
        net = AttentionQNetwork.from_env(env).eval()
        net.encoder = torch.nn.Identity()
        obs = torch.rand(1, env.obs_dim)
        shop_start = env.TEAM_SIZE * env.team_slot_dim
        food_start = shop_start + env.SHOP_PET_SLOTS * env.shop_pet_dim
        n = env.TEAM_SIZE

        def changed(start, size):
            other = obs.clone()
            other[:, start : start + size] += 1
            return set(torch.nonzero(net(obs) != net(other))[:, 1].tolist())

        for i in range(env.SHOP_PET_SLOTS):
            expected = {env.BUY_PET_START + i * n + t for t in range(n)}
            expected.add(env.FREEZE_START + i)
            start = shop_start + i * env.shop_pet_dim
            self.assertEqual(changed(start, env.shop_pet_dim), expected)
        for i in range(env.SHOP_FOOD_SLOTS):
            expected = {env.BUY_FOOD_START + i * n + t for t in range(n)}
            expected.add(env.FREEZE_START + env.SHOP_PET_SLOTS + i)
            start = food_start + i * env.shop_food_dim
            self.assertEqual(changed(start, env.shop_food_dim), expected)
        for t in range(n):
            expected = {env.SELL_START + t}
            expected |= {env.BUY_PET_START + i * n + t for i in range(env.SHOP_PET_SLOTS)}
            expected |= {env.BUY_FOOD_START + i * n + t for i in range(env.SHOP_FOOD_SLOTS)}
            expected |= {
                env.MOVE_START + m for m, pair in enumerate(env.move_pairs) if t in pair
            }
            self.assertEqual(changed(t * env.team_slot_dim, env.team_slot_dim), expected)

    def test_attention_ignores_shop_order(self):
        env = self.env
        net = AttentionQNetwork.from_env(env).eval()
        obs = torch.rand(1, env.obs_dim)
        a = env.TEAM_SIZE * env.team_slot_dim
        b, c = a + env.shop_pet_dim, a + 2 * env.shop_pet_dim
        swapped = torch.cat([obs[:, :a], obs[:, b:c], obs[:, a:b], obs[:, c:]], dim=1)
        q, q_swapped = net(obs)[0], net(swapped)[0]
        first = slice(env.BUY_PET_START, env.BUY_PET_START + 5)
        second = slice(env.BUY_PET_START + 5, env.BUY_PET_START + 10)
        torch.testing.assert_close(q[first], q_swapped[second])
        torch.testing.assert_close(q[second], q_swapped[first])

    def test_save_and_load(self):
        obs = torch.rand(2, self.env.obs_dim)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "model.pt")
            for cls in [QNetwork, AttentionQNetwork]:
                net = cls.from_env(self.env).eval()
                save_network(net, path)
                loaded = load_network(path)
                self.assertIs(type(loaded), cls)
                torch.testing.assert_close(loaded(obs), net(obs))

    def test_old_inputs(self):
        """Old checkpoints play like before, although more inputs work now."""
        env = self.env
        obs = torch.rand(2, env.obs_dim)
        old_obs = obs.clone()
        shop = env.TEAM_SIZE * env.team_slot_dim + 6 * env.shop_pet_dim + 2 * env.shop_food_dim
        for start in [0, shop + env.shop_global_dim]:
            for i in range(env.TEAM_SIZE):
                end = start + (i + 1) * env.team_slot_dim
                old_obs[:, end - env.battle_stat_dim + 1 : end] = 0
        old_obs[:, shop] = 1 / 6
        old_obs[:, shop + 2 : shop + 4] = 0

        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "model.pt")
            for cls, name in [(QNetwork, "mlp"), (AttentionQNetwork, "attention")]:
                net = cls.from_env(env).eval()
                weights = net.state_dict()
                torch.save({"network": name, "config": net.config, "weights": weights}, path)
                torch.testing.assert_close(
                    load_network(path)(obs), net(old_obs), atol=1e-5, rtol=1e-4
                )
            ### The oldest checkpoints only have the weights of an MLP
            net = QNetwork.from_env(env).eval()
            torch.save(net.state_dict(), path)
            torch.testing.assert_close(
                load_network(path)(obs), net(old_obs), atol=1e-5, rtol=1e-4
            )

    def test_train_all_models(self):
        for model in sap_dqn.MODELS:
            with self.subTest(model=model), tempfile.TemporaryDirectory() as folder:
                sap_dqn.train(
                    model=model,
                    total_steps=80,
                    buffer_size=100,
                    batch_size=8,
                    learning_starts=20,
                    save_dir=folder,
                )
                net = load_network(os.path.join(folder, "dqn_final.pt"))
                expected = sap_dqn.MODELS[model]["network"]
                self.assertIs(type(net), sap_dqn.NETWORKS[expected])

                ### The command line does not replace an earlier run
                with self.assertRaises(SystemExit):
                    sap_dqn.main(["--model", model, "--save-dir", folder])


if __name__ == "__main__":
    unittest.main()
