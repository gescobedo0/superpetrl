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


if __name__ == "__main__":
    unittest.main()
