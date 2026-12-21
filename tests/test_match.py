import json
import os
import random
import sys
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sap_env"))

try:
    import evaluate
    import match
    import play
except ModuleNotFoundError as e:
    if e.name != "gymnasium":
        raise
    match = None

from sapai import Food, Pet, Team
from sapai.data import data


def make_team(*pets):
    """Takes (name, attack, health) for every pet."""
    team = []
    for name, attack, health in pets:
        pet = Pet(name)
        pet._attack, pet._health = attack, health
        team.append(pet)
    return Team(team)


@unittest.skipIf(match is None, "gymnasium is not installed")
class TestMatch(unittest.TestCase):
    def setUp(self):
        random.seed(0)
        np.random.seed(0)

    def test_shared_battle(self):
        game = match.Match()
        weak, strong = game.seats
        weak.player.team = make_team(("fish", 1, 1))
        strong.player.team = make_team(("fish", 9, 9))
        game.fight()
        self.assertEqual((weak.player.lives, strong.player.lives), (9, 10))
        self.assertEqual((weak.player.wins, strong.player.wins), (0, 1))
        self.assertEqual(weak.last_battle_outcome, "loss")
        self.assertEqual(strong.last_battle_outcome, "win")
        self.assertEqual(weak.last_survivors, (0, 1))
        self.assertEqual(strong.last_survivors, (1, 0))
        ### Both see the team that they fought against
        self.assertEqual(weak.last_opponent_team[0].pet.attack, 9)
        self.assertEqual(strong.last_opponent_team[0].pet.attack, 1)
        self.assertEqual([seat.player.turn for seat in game.seats], [2, 2])
        ### Later changes of the other team stay hidden
        strong.player.team[0].pet._attack = 20
        self.assertEqual(weak.last_opponent_team[0].pet.attack, 9)

    def test_match_ends(self):
        bots = [evaluate.random_bot, evaluate.scripted_bot]
        result = match.play_match(bots, seed=1, lives=3)
        self.assertEqual(result["winner"], 1)
        self.assertEqual(result["lives"][0], 0)
        self.assertEqual(result, match.play_match(bots, seed=1, lives=3))

    def test_illegal_actions(self):
        game = match.Match()
        for action in [0, -1, 75, game.seats[0].SELL_START]:
            with self.assertRaises(ValueError):
                game.act(0, action)
        self.assertEqual(game.turn, 1)

    def test_human_seat(self):
        seat = match.HumanSeat()
        seat.reset(seed=0)
        ### Untargeted food needs any pet, not one in the first slot
        seat.player.team = Team([])
        seat.player.team[3].obj = Pet("fish")
        seat._get_shop_food_slots()[0].obj = Food("salad-bowl")
        self.assertTrue(seat.action_masks()[seat.BUY_FOOD_START])
        self.assertFalse(match.Seat.action_masks(seat)[seat.BUY_FOOD_START])
        seat.step(seat.BUY_FOOD_START)
        self.assertEqual(seat.player.team[3].pet.attack, Pet("fish").attack + 1)
        self.assertFalse(seat.action_masks()[seat.SELL_START])
        ### No limit on moves
        for i in range(60):
            pair = (3, 4) if i % 2 == 0 else (4, 3)
            action = seat.MOVE_START + seat.move_pairs.index(pair)
            self.assertTrue(seat.action_masks()[action])
            seat.step(action)
        self.assertEqual(seat.player.turn, 1)

    def test_untargeted_food_matches_environment(self):
        seat = match.HumanSeat()
        seat.reset(seed=0)
        slot = seat._get_shop_food_slots()[0]
        found = set()
        for name in data["foods"]:
            slot.obj = Food(name)
            if seat.is_untargeted(slot):
                found.add(name)
        self.assertEqual(found, set(sys.modules["sap_env"].NON_TARGETED_FOODS))

    def test_replay(self):
        fight = match.Seat()._run_battle(
            make_team(("cricket", 1, 2), ("fish", 2, 2)), make_team(("fish", 9, 9))
        )
        frames = play.replay(fight["battle"])
        self.assertEqual(frames[0]["teams"][0][0]["name"], "Cricket")
        events = [event for frame in frames for event in frame["events"]]
        self.assertIn("Your Cricket summons Zombie Cricket", events)
        self.assertIn("Your Fish faints", events)
        self.assertNotIn("Enemy Fish faints", events)
        left = [sum(pet is not None for pet in team) for team in frames[-1]["teams"]]
        self.assertEqual(left, [0, 1])

    def test_random_games_on_server(self):
        game = play.Game({"scripted": "scripted", "random": "random"})
        server = ThreadingHTTPServer(("127.0.0.1", 0), play.make_handler(game))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

        def request(path, body=None, headers=None):
            req = urllib.request.Request(
                f"http://127.0.0.1:{server.server_port}{path}",
                None if body is None else json.dumps(body).encode(),
                {"Content-Type": "application/json", **(headers or {})},
            )
            try:
                with urllib.request.urlopen(req, timeout=30) as response:
                    return response.status, response.read()
            except urllib.error.HTTPError as e:
                return e.code, e.read()

        self.assertIn(b"<title>", request("/")[1])
        for opponent in ["scripted", "random"]:
            status, body = request("/api/new", {"opponent": opponent, "lives": 3})
            state = json.loads(body)
            while not state["finished"]:
                for _ in range(random.randint(0, 12)):
                    action = random.choice(state["legal"])
                    if action:
                        status, body = request("/api/act", {"action": action})
                        self.assertEqual(status, 200, body)
                        state = json.loads(body)
                status, body = request("/api/end", {})
                self.assertEqual(status, 200, body)
                state = json.loads(body)
                self.assertGreater(len(state["battle"]["frames"]), 0)
            self.assertEqual(request("/api/end", {})[0], 400)

        for body in [{"action": 0}, {"action": "1"}, {}, []]:
            self.assertEqual(request("/api/act", body)[0], 400)
        self.assertEqual(request("/api/new", {"opponent": "../x.pt"})[0], 400)
        ### Other websites are refused
        self.assertEqual(request("/api/state", None, {"Host": "evil.example"})[0], 403)
        self.assertEqual(request("/api/end", {}, {"Content-Type": "text/plain"})[0], 415)


if __name__ == "__main__":
    unittest.main()
