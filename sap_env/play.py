"""
Play against a bot in your browser:

    python play.py

Opens a page on http://localhost:8000 that only this computer can reach. The
opponent can be chosen on the page: the scripted bot, the random bot, or any
model trained with sap_dqn.py. Other checkpoints can be added by path:

    python play.py checkpoints/dqn_step_500000.pt
"""
import argparse
import json
import os
import re
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import evaluate  # Also makes sure that the engine of this repository is used
from match import HumanSeat, Match, Seat
from sapai.data import data

PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "play.html")
PET_RE = re.compile(r"(pet-\S+) (-?\d+)-(-?\d+) (\S+) (\d+)-(\d+)")
HUMAN, BOT = 0, 1

# Names of effects in the engine, if the default wording is not clear
EFFECTS = {
    "DealDamage": "damages",
    "splash": "splashes",
    "ModifyStats": "changes the stats of",
    "OneOf": "changes the stats of",
    "TransferStats": "transfers stats with",
    "ReduceHealth": "reduces the health of",
    "ApplyStatus": "gives a status to",
    "RespawnPet": "comes back as",
    "Swallow": "swallows",
}


# ----------------------------------------------------------------------
# 1. Descriptions of pets and food for the page
# ----------------------------------------------------------------------
def describe_pet(name, attack, health, status, level, experience):
    entry = data["pets"][name]
    ability = entry.get(f"level{level}Ability") or {}
    return {
        "name": entry["name"],
        "emoji": entry["image"]["unicodeCodePoint"],
        "attack": int(attack),
        "health": int(health),
        "level": int(level),
        "experience": int(experience),
        "status": data["statuses"][status]["name"] if status in data["statuses"] else None,
        "ability": ability.get("description", "No ability"),
    }


def describe_slot(slot):
    pet = slot.obj
    if pet.name == "pet-none":
        return None
    return describe_pet(
        pet.name, pet.attack, pet.health, pet.status, pet.level, pet.experience
    )


def describe_offer(seat, slot):
    if slot is None or slot.obj.name in ("pet-none", "food-none"):
        return None
    if slot.obj.name.startswith("pet-"):
        offer = describe_slot(slot)
    else:
        entry = data["foods"][slot.obj.name]
        offer = {
            "name": entry["name"],
            "emoji": entry["image"]["unicodeCodePoint"],
            "ability": entry["ability"]["description"],
            "untargeted": seat.is_untargeted(slot),
        }
    return {**offer, "cost": slot.cost, "frozen": bool(slot.frozen)}


# ----------------------------------------------------------------------
# 2. Battle replay
# ----------------------------------------------------------------------
def parse_pet(text):
    found = PET_RE.search(text) if isinstance(text, str) else None
    if found is None or found.group(1) == "pet-none":
        return None
    return describe_pet(*found.groups())


def parse_teams(teams):
    return [[parse_pet(pet) for pet in team] for team in teams]


def flatten(items):
    for item in items:
        if isinstance(item, (list, tuple)):
            yield from flatten(item)
        else:
            yield item


def describe_event(event):
    """Turns an event that the engine recorded into a sentence."""
    kind, position, pet, targets = event[:4]
    pet = parse_pet(pet)
    if pet is None:
        return None
    side = "Your" if int(position[0]) == HUMAN else "Enemy"
    who = f"{side} {pet['name']}"
    names = [target["name"] for target in map(parse_pet, flatten(targets)) if target]
    listed = ", ".join(names)
    if kind == "Attack":
        return f"{who} and {listed} attack each other"
    if kind == "Fainted":
        return f"{who} faints"
    if kind.startswith("Summon"):
        return f"{who} summons {listed}" if names else None
    if kind in EFFECTS:
        return f"{who} {EFFECTS[kind]} {listed}" if names else None
    action = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", kind).lower()
    return f"{who}: {action}" + (f" ({listed})" if names else "")


def replay(battle):
    """Returns the frames of a battle, each with both teams and what happened."""
    history = battle.battle_history
    frames = [{"teams": parse_teams(history["init"]), "events": []}]
    for name, phases in history.items():
        if name == "init":
            continue
        events = [
            describe_event(event)
            for phase, entries in phases.items()
            if not phase.startswith("phase_move")
            for event in entries
        ]
        moves = phases.get("phase_move_end")
        if not moves:
            continue  # The battle crashed in this phase
        frame = {"teams": parse_teams(moves[1]), "events": [e for e in events if e]}
        if frame["events"] or frame["teams"] != frames[-1]["teams"]:
            frames.append(frame)
    return frames


# ----------------------------------------------------------------------
# 3. Game
# ----------------------------------------------------------------------
class Game:
    def __init__(self, bots):
        self.bots = bots  # {label: name or path}
        self.loaded = {}
        self.new(next(iter(bots)))

    def new(self, opponent, lives=10):
        if opponent not in self.bots:
            raise ValueError("Unknown opponent")
        if type(lives) is not int or not 1 <= lives <= 10:
            raise ValueError("Lives must be between 1 and 10")
        if opponent not in self.loaded:
            self.loaded[opponent] = evaluate.make_bot(self.bots[opponent], Seat())
        self.opponent = opponent
        self.match = Match(lives, seats=[HumanSeat(), Seat()])

    def act(self, action):
        if type(action) is not int:
            raise ValueError("Unknown action")
        self.match.act(HUMAN, action)

    def end_turn(self):
        if self.match.finished:
            raise ValueError("The match is over")
        # The bot can't see the player's new team, only that of the last battle
        self.match.let_bot_shop(BOT, self.loaded[self.opponent])
        fight = self.match.fight()
        return {
            "frames": replay(fight["battle"]),
            "result": self.match.seats[HUMAN].last_battle_outcome,
        }

    def state(self):
        seat, enemy = self.match.seats
        last = seat.last_opponent_team
        mask = seat.action_masks() if not self.match.finished else []
        return {
            "opponents": list(self.bots),
            "opponent": self.opponent,
            "turn": self.match.turn,
            "maxTurns": seat.max_turns,
            "gold": seat.player.gold,
            "tier": seat.player.shop.tier_avail,
            "lives": [seat.player.lives, enemy.player.lives],
            "wins": [seat.player.wins, enemy.player.wins],
            "finished": self.match.finished,
            "winner": self.match.winner,
            "team": [describe_slot(slot) for slot in seat.player.team.slots],
            "shopPets": [describe_offer(seat, s) for s in seat._get_shop_pet_slots()],
            "shopFoods": [describe_offer(seat, s) for s in seat._get_shop_food_slots()],
            "enemyTeam": [describe_slot(slot) for slot in last.slots] if last else None,
            "legal": [i for i, legal in enumerate(mask) if legal],
            "actions": {
                "roll": seat.ROLL,
                "buyPet": seat.BUY_PET_START,
                "buyFood": seat.BUY_FOOD_START,
                "sell": seat.SELL_START,
                "freeze": seat.FREEZE_START,
                "move": seat.MOVE_START,
                "movePairs": [list(pair) for pair in seat.move_pairs],
            },
        }


# ----------------------------------------------------------------------
# 4. Web server
# ----------------------------------------------------------------------
def make_handler(game):
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, status, body, content_type="application/json"):
            if not isinstance(body, bytes):
                body = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", f"{content_type}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def is_local(self):
            """Other websites must not be able to use this server."""
            host = self.headers.get("Host", "").rsplit(":", 1)[0]
            if host in ("localhost", "127.0.0.1"):
                return True
            self.reply(403, {"error": "Open this page on localhost"})
            return False

        def do_GET(self):
            if not self.is_local():
                return
            if self.path == "/":
                with open(PAGE, "rb") as f:
                    self.reply(200, f.read(), "text/html")
            elif self.path == "/api/state":
                with lock:
                    state = game.state()
                self.reply(200, state)
            else:
                self.reply(404, {"error": "Not found"})

        def do_POST(self):
            # Read the request first, so that refusals reach the browser
            raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if not self.is_local():
                return
            if self.headers.get("Content-Type") != "application/json":
                self.reply(415, {"error": "Expected JSON"})
                return
            battle = None
            try:
                body = json.loads(raw)
                if not isinstance(body, dict):
                    raise ValueError("Expected an object")
                with lock:
                    if self.path == "/api/new":
                        game.new(body.get("opponent"), body.get("lives", 10))
                    elif self.path == "/api/act":
                        game.act(body.get("action"))
                    elif self.path == "/api/end":
                        battle = game.end_turn()
                    else:
                        raise ValueError("Unknown request")
                    state = game.state()
            except ValueError as e:
                self.reply(400, {"error": str(e)})
                return
            self.reply(200, {**state, "battle": battle})

    return Handler


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("checkpoints", nargs="*", help="more opponents to choose from")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true", help="don't open the page")
    args = parser.parse_args(argv)

    names = evaluate.find_bots([*args.checkpoints, "scripted", "random", *evaluate.MODELS])
    game = Game(dict(zip(evaluate.bot_labels(names), names)))
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(game))
    url = f"http://localhost:{args.port}"
    print(f"Play at {url} (press Ctrl+C to stop)", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
