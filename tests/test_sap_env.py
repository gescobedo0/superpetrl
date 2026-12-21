import os
import sys
import unittest

import numpy as np

from sapai import Battle, Pet, Player, Shop, Team
from sapai.data import data

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sap_env"))

try:
    from sap_env import SuperAutoPetsEnv
except ModuleNotFoundError as e:
    if e.name != "gymnasium":
        raise
    SuperAutoPetsEnv = None


class TestEngineRules(unittest.TestCase):
    def test_rolled_canned_food(self):
        player = Player(shop=Shop(["fish", "canned-food"]), team=["fish"])
        ### Rolled foods are not connected to a shop
        player.shop[1].obj.shop = None
        player.buy_food(1, 0)
        self.assertEqual((player.shop.shop_attack, player.shop.shop_health), (2, 1))
        self.assertEqual(player.shop[0].obj.attack, 4)
        self.assertEqual(player.team[0].pet.attack, 2)

    def test_canned_food_without_shop_pets(self):
        player = Player(shop=Shop(["canned-food"]), team=["fish"])
        player.buy_food(0)
        self.assertEqual((player.shop.shop_attack, player.shop.shop_health), (2, 1))

    def test_shop_advances_with_turn(self):
        player = Player()
        tiers = set()
        for turn in range(1, 13):
            rules = data["turns"][f"turn-{min(turn, 11)}"]
            self.assertEqual(len(player.shop.pets), rules["animalShopSlots"])
            self.assertEqual(len(player.shop.foods), rules["foodShopSlots"])
            for _ in range(20):
                player.shop.roll()
                for pet in player.shop.pets:
                    tier = data["pets"][pet.name]["tier"]
                    self.assertLessEqual(tier, rules["tiersAvailable"])
                    tiers.add(tier)
            player.start_turn()
        self.assertEqual(tiers, {1, 2, 3, 4, 5, 6})

    def test_shop_refills_after_buys_and_levelup(self):
        player = Player()
        for _ in range(2):
            player.shop.buy(0)
        player.shop.levelup()
        player.roll()
        self.assertEqual((len(player.shop.pets), len(player.shop.foods)), (3, 1))

    def test_merge_keeps_all_experience(self):
        def make(level, experience):
            pet = Pet("fish")
            pet.level, pet.experience = level, experience
            return pet

        base = {1: 0, 2: 2, 3: 5}
        states = [(1, 0), (1, 1), (2, 0), (2, 1), (2, 2)]
        for a in states:
            for b in states:
                player = Player(team=Team([make(*a), make(*b)]))
                shop_size = len(player.shop)
                player.combine(0, 1)
                pet = player.team[0].pet
                total = min(5, base[a[0]] + a[1] + base[b[0]] + b[1] + 1)
                with self.subTest(a=a, b=b):
                    self.assertEqual(base[pet.level] + pet.experience, total)
                    self.assertTrue(player.team[1].empty)
                    ### A new shop pet only appears for a real levelup
                    levelup = pet.level > max(a[0], b[0])
                    self.assertEqual(len(player.shop) - shop_size, int(levelup))

    def test_levelup_pets_in_shop(self):
        player = Player()
        player.shop.shop_attack = 2
        player.shop.levelup()
        player.shop.levelup()
        kinds = [slot.slot_type for slot in player.shop]
        self.assertEqual(kinds, ["pet"] * 3 + ["levelup"] * 2 + ["food"])
        pet = player.shop[3].obj
        self.assertEqual(data["pets"][pet.name]["tier"], 2)
        self.assertEqual(pet.attack, data["pets"][pet.name]["baseAttack"] + 2)

        ### A frozen one is kept, the other one disappears when rolling
        player.shop[3].freeze()
        player.roll()
        self.assertEqual(player.shop.pets.count(pet), 1)
        self.assertEqual((len(player.shop.pets), len(player.shop.foods)), (3, 1))

    def test_frozen_food_survives_levelup_and_new_turn(self):
        player = Player()
        food_slot = player.shop[3]
        food = food_slot.obj
        food_slot.freeze()
        player.shop.levelup()
        player.start_turn()
        self.assertIs(player.shop[3].obj, food)
        self.assertEqual((len(player.shop.pets), len(player.shop.foods)), (3, 1))

    def test_parrot_copies_again_each_turn(self):
        player = Player(shop=Shop(["fish"]), team=["ant", "parrot"])
        parrot = player.team[1].pet
        for _ in range(2):
            player.end_turn()
            self.assertEqual(parrot.ability["trigger"], "Faint")
            player.start_turn()
            self.assertEqual(parrot.ability["trigger"], "EndOfTurn")


class TestBattleCrashes(unittest.TestCase):
    def test_shark_ignores_enemy_faint(self):
        battle = Battle(Team(["bison"]), Team(["shark"]))  # 4/4 vs 4/4
        self.assertEqual(battle.battle(), 2)

    def test_shark_still_triggers_on_friend_faint(self):
        battle = Battle(Team(["fish", "shark"]), Team([Pet("fish")]))
        battle.battle()
        self.assertEqual(battle.t0[0].pet.attack, 6)

    def test_lone_crab(self):
        self.assertEqual(Battle(Team(["crab"]), Team(["leopard"])).battle(), 1)

    def test_parrot_copies_rooster(self):
        player = Player(team=["rooster", "parrot"])
        player.end_turn()
        self.assertEqual(Battle(player.team, Team(["dragon"])).battle(), 0)

    def test_tiger_repeats_copied_ability(self):
        player = Player(team=["mosquito", "parrot", "tiger"])
        player.end_turn()
        battle = Battle(player.team, Team([Pet("mammoth")]))
        battle.start()
        ### 1 damage each from mosquito, parrot and the repeat of parrot
        self.assertEqual(battle.t1[0].pet.health, 10 - 3)

    def test_pet_summoned_in_shop_is_connected(self):
        player = Player(shop=Shop(["sleeping-pill"]), team=["spider"])
        player.buy_food(0, 0)
        summoned = player.team[player.team.get_fidx()[0]].pet
        self.assertNotEqual(summoned.name, "pet-spider")
        self.assertIs(summoned.shop, player.shop)
        self.assertIs(summoned.player, player)

    def test_eagle_summon_with_tiger_and_full_team(self):
        team = Team(["eagle", "tiger", "fish", "fish", "fish"])
        Battle(team, Team(["dragon"])).battle()

    def test_butterfly_ignores_other_summons(self):
        team = Team(["fish", "butterfly"])
        butterfly = team[1].pet
        activated, _, _ = butterfly.friend_summoned_trigger(team[0].pet)
        self.assertFalse(activated)

    def test_lone_butterfly(self):
        Battle(Team(["butterfly"]), Team(["fish"])).battle()


@unittest.skipIf(SuperAutoPetsEnv is None, "gymnasium is not installed")
class TestSapEnv(unittest.TestCase):
    def make_env(self, team, shop=None):
        env = SuperAutoPetsEnv()
        env.reset(seed=0)
        env.player = Player(team=Team(team), shop=Shop(shop or ["fish"]))
        return env

    def names(self, env):
        return [slot.pet.name for slot in env.player.team]

    def test_starts_on_turn_one(self):
        env = SuperAutoPetsEnv()
        env.reset()
        self.assertEqual((env.player.turn, env.player.shop.turn), (1, 1))
        self.assertEqual(env.player.gold, 10)

    def test_random_target_foods(self):
        for food, n, gain in [("salad-bowl", 2, 1), ("sushi", 3, 1), ("pizza", 2, 2)]:
            env = self.make_env(["fish"] * 5, [food])
            env.step(env.BUY_FOOD_START)
            attacks = sorted(slot.pet.attack for slot in env.player.team)
            self.assertEqual(attacks, [2] * (5 - n) + [2 + gain] * n)

    def test_targeted_food(self):
        env = self.make_env(["fish", "fish"], ["pear"])
        env.step(env.BUY_FOOD_START + 1)
        self.assertEqual([s.pet.attack for s in env.player.team][:2], [2, 4])

    def test_apple_can_target_any_pet(self):
        env = self.make_env(["fish", "fish", "fish"], ["apple"])
        mask = env.action_masks()[env.BUY_FOOD_START : env.BUY_FOOD_START + 5]
        self.assertEqual(mask.tolist(), [True, True, True, False, False])
        env.step(env.BUY_FOOD_START + 2)
        self.assertEqual([s.pet.attack for s in env.player.team][:3], [2, 2, 3])

    def test_buy_pet_leaves_others_in_place(self):
        env = self.make_env(["fish", "horse", "ant"], ["pig"])
        env.player.team.remove(env.player.team[1].pet)
        env.step(env.BUY_PET_START + 4)
        self.assertEqual(
            self.names(env), ["pet-fish", "pet-none", "pet-ant", "pet-none", "pet-pig"]
        )

    def test_status_is_encoded(self):
        env = self.make_env(["fish"])
        pet = env.player.team[0].pet
        statuses = slice(env.num_pets, env.num_pets + env.num_statuses)
        self.assertEqual(env._encode_pet_base(pet)[statuses].sum(), 0)
        for name, idx in env.status_to_idx.items():
            pet.status = name
            np.testing.assert_array_equal(
                np.flatnonzero(env._encode_pet_base(pet)[statuses]), [idx]
            )

    def test_end_of_turn_ability(self):
        env = self.make_env(["fish", "giraffe"])
        env.step(env.END_TURN)
        self.assertEqual(env.player.team[0].pet.attack, 3)

    def test_last_result_is_passed_on(self):
        for team, opponent, expected in [
            (["dragon"], ["ant"], True),
            (["ant"], ["dragon"], False),
            (["fish"], ["fish"], None),
        ]:
            env = self.make_env(team)
            env.opponent_team = Team(opponent)
            env.step(env.END_TURN)
            self.assertIs(env.player.lf_winner, expected)

    def test_levelup_pet_is_visible_and_buyable(self):
        env = SuperAutoPetsEnv()
        env.reset(seed=0)
        env.player.team = Team(["fish", "fish", "fish"])
        env.player.team.player = env.player
        for other in (1, 2):
            obs, *_ = env.step(env.MOVE_START + env.move_pairs.index((other, 0)))
        slot = env._get_shop_pet_slots()[3]
        self.assertEqual(slot.slot_type, "levelup")
        start = env.TEAM_SIZE * env.team_slot_dim + 3 * env.shop_pet_dim
        seen = np.flatnonzero(obs[start : start + env.num_pets])
        self.assertEqual([env.pet_names[i] for i in seen], [slot.obj.name])
        self.assertEqual(obs.shape, (env.obs_dim,))

        mask = env.action_masks()
        buy = env.BUY_PET_START + 3 * env.TEAM_SIZE + 4
        self.assertTrue(mask[buy] and mask[env.FREEZE_START + 3])
        env.step(buy)
        self.assertIs(env.player.team[4].pet, slot.obj)
        self.assertEqual(env.player.gold, 7)

    def test_merge_in_env(self):
        env = self.make_env(["fish", "ant", "fish"])
        high = env.player.team[0].pet
        high.level = 2
        env.step(env.MOVE_START + env.move_pairs.index((0, 2)))
        self.assertEqual(self.names(env)[:3], ["pet-none", "pet-ant", "pet-fish"])
        merged = env.player.team[2].pet
        self.assertEqual((merged.level, merged.experience), (2, 1))

        ### Level 3 pets only move, they never merge
        env = self.make_env(["fish", "fish"])
        env.player.team[0].pet.level = 3
        env.step(env.MOVE_START + env.move_pairs.index((0, 1)))
        self.assertEqual(len(env.player.team), 2)

    def test_free_actions_are_limited(self):
        env = self.make_env(["fish", "ant", "fish"], ["pig"])
        move = env.MOVE_START + env.move_pairs.index((0, 1))
        merge = env.MOVE_START + env.move_pairs.index((0, 2))
        for _ in range(env.MAX_FREE_ACTIONS_PER_TURN):
            _, reward, *_ = env.step(move)
            self.assertAlmostEqual(reward, -env.FREE_ACTION_PENALTY)
        mask = env.action_masks()
        self.assertFalse(mask[env.FREEZE_START : env.FREEZE_END].any())
        self.assertFalse(mask[move])
        ### Merging, buying and rolling are still possible
        self.assertEqual(self.names(env)[:3], ["pet-fish", "pet-ant", "pet-fish"])
        self.assertTrue(mask[merge] and mask[env.ROLL] and mask[env.BUY_PET_START + 3])
        _, reward, *_ = env.step(merge)
        self.assertEqual(reward, 0)
        env.step(env.END_TURN)
        self.assertTrue(env.action_masks()[env.FREEZE_START])

    def opponent_names(self, env, obs):
        start = env.obs_dim - env.global_dim - env.TEAM_SIZE * env.team_slot_dim
        names = []
        for i in range(env.TEAM_SIZE):
            species = obs[start + i * env.team_slot_dim :][: env.num_pets]
            names += [env.pet_names[j] for j in np.flatnonzero(species)]
        return names

    def test_only_previous_opponent_is_observed(self):
        env = self.make_env(["fish"])
        teams = iter([Team(["pig", "ant"]), Team(["horse"])])
        env._get_opponent_team = lambda: next(teams)
        obs, _ = env.reset()
        self.assertEqual(self.opponent_names(env, obs), [])
        obs, *_ = env.step(env.END_TURN)
        self.assertEqual(self.opponent_names(env, obs), ["pet-pig", "pet-ant"])

    def test_survivor_reward_counts_survivors(self):
        ### Dragon beats both fish without fainting: +1 win, +0.1 for 1 vs 0 left
        env = self.make_env(["dragon"])
        env.set_shaping_weight(0)
        env.opponent_team = Team(["fish", "fish"])
        _, reward, *_ = env.step(env.END_TURN)
        self.assertAlmostEqual(reward, 1.1)
        dragon = env.player.team[0].pet
        self.assertEqual(env.pet_battle_stats[id(dragon)][0], 1)
        for slot in env.last_opponent_team:
            if not slot.empty:
                self.assertEqual(env.opp_battle_stats[id(slot.pet)][0], 0)

    def test_generated_teams(self):
        env = self.make_env(["fish"])
        for turn in range(1, 16):
            for _ in range(20):
                for slot in env._generate_random_team(turn):
                    if slot.empty:
                        continue
                    info = data["pets"][slot.pet.name]
                    self.assertIn("StandardPack", info["packs"])
                    self.assertEqual(
                        slot.pet._attack - info["baseAttack"],
                        {1: 0, 2: 2, 3: 5}[slot.pet.level],
                    )

    def test_battle_stats(self):
        env = self.make_env(["cricket", "fish"])
        cricket, fish = [slot.pet for slot in env.player.team][:2]
        fish._attack, fish._health = 5, 10
        enemy = Pet("fish")
        enemy._attack, enemy._health = 3, 7
        fight = env._run_battle(env.player.team, Team([enemy]))
        env._apply_battle(fight, Team([enemy]))
        ### Cricket (1/2) and its zombie (1/1) faint, then fish (5/10) wins
        stats = env.pet_battle_stats[id(cricket)]
        np.testing.assert_allclose(stats[:6], [0, 1 / 50, 2 / 50, 0, 0.1, 0], atol=1e-6)
        summoned = 6 + env.pet_to_idx["pet-zombie-cricket"]
        self.assertAlmostEqual(float(stats[summoned]), 0.2, places=5)
        self.assertAlmostEqual(float(stats[6:].sum()), 0.2, places=5)
        stats = env.pet_battle_stats[id(fish)]
        np.testing.assert_allclose(stats[:6], [1, 5 / 50, 3 / 50, 0.2, 0.1, 0], atol=1e-6)

    def test_shop_inputs(self):
        env = SuperAutoPetsEnv()
        env.reset(seed=0)
        start = 5 * env.team_slot_dim + 6 * env.shop_pet_dim + 2 * env.shop_food_dim
        self.assertAlmostEqual(float(env._get_obs()[start]), 1 / 6, places=5)
        for _ in range(2):
            env.player.end_turn()
            env.player.start_turn()
        env.player.shop.shop_attack = 2
        self.assertAlmostEqual(float(env._get_obs()[start]), 2 / 6, places=5)
        self.assertAlmostEqual(float(env._get_obs()[start + 2]), 2 / 50, places=5)

    def test_endless_battle_is_a_draw(self):
        env = self.make_env(["fish"])
        pets = [Pet("fish"), Pet("fish")]
        for pet in pets:
            pet._attack = 0
        with self.assertWarnsRegex(RuntimeWarning, "does not end"):
            fight = env._run_battle(*(Team([pet]) for pet in pets))
        self.assertEqual((fight["winner"], fight["crashed"]), (2, True))

    def test_battle_crash_is_reported(self):
        import sap_env

        class BrokenBattle(sap_env.RecordedBattle):
            def attack(self, battle_iter):
                raise ValueError("broken")

        env = self.make_env(["fish"])
        env.set_shaping_weight(0)
        original, sap_env.RecordedBattle = sap_env.RecordedBattle, BrokenBattle
        try:
            with self.assertWarns(RuntimeWarning):
                _, reward, *_ = env.step(env.END_TURN)
        finally:
            sap_env.RecordedBattle = original
        self.assertEqual((env.battle_errors, reward), (1, 0))


if __name__ == "__main__":
    unittest.main()
