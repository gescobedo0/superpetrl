from sapai import Team, Battle

b = Battle(Team(["ant", "cricket"]), Team(["mosquito", "beaver"]))
b.battle()

print("Keys:", list(b.battle_history.keys()))
first_key = next(iter(b.battle_history))
print("Sample entry:", first_key, "->", b.battle_history[first_key])