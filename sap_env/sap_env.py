import copy
from collections import defaultdict, deque
import numpy as np
import gymnasium as gym
import random
import re
import warnings
from gymnasium import spaces

from sapai import Player, Team, Battle, Pet
from sapai.data import data as sapai_data

SLOT_RE = re.compile(r"<\s*Slot\s+(pet-[^\s]+)\s+(\d+)-(\d+)\s+([^\s]+)\s+(\d+)-(\d+)\s*>")

# Non-targeted food items in Super Auto Pets (masked to slot 0 only)
NON_TARGETED_FOODS = {
    "food-salad-bowl",
    "food-canned-food",
    "food-sushi",
    "food-pizza",
}


class SuperAutoPetsEnv(gym.Env):
    """
    Production-grade Gymnasium environment for Super Auto Pets (1v1 / Arena).
    Observation: Flat float32 vector in [0, 1] containing:
      - Your 5 team slots (species, status, stats, level, xp, battle stats + summon counts)
      - Shop pet slots (6) & food slots (2) + frozen flags + costs
      - Shop-wide modifiers (tier, roll cost, perm attack/health bonus)
      - Opponent's most recent 5 team slots (same encoding as your team)
      - Global scalars (turn, gold, lives, wins, last battle outcome one-hot)

    Action Space: 75 discrete actions
      - 0:       End Turn
      - 1:       Roll Shop
      - 2-31:    Buy Pet (6 shop pet slots x 5 team slots)
      - 32-41:   Buy Food (2 shop food slots x 5 team slots; non-targeted masked to slot 0)
      - 42-46:   Sell Pet (5 team slots)
      - 47-54:   Freeze / Unfreeze (6 shop pet + 2 shop food)
      - 55-74:   Move-and-Shift / Merge (20 ordered pairs src != dst)
    """

    metadata = {"render_modes": ["human"]}

    TEAM_SIZE = 5
    SHOP_PET_SLOTS = 6
    SHOP_FOOD_SLOTS = 2
    MAX_SHOP_ACTIONS_PER_TURN = 50
    # Moves and freezes cost no gold, so limit and lightly penalize them.
    # Merges are exempt because each one uses up a pet.
    MAX_FREE_ACTIONS_PER_TURN = 10
    FREE_ACTION_PENALTY = 0.01
    # Total +attack/+health a pet has gained from the merges needed for its level
    LEVEL_STAT_BONUS = {1: 0, 2: 2, 3: 5}

    def __init__(self, max_turns: int = 20, shaping_weight: float = 1.0, render_mode=None):
        super().__init__()
        self.max_turns = max_turns
        self.shaping_weight = float(np.clip(shaping_weight, 0.0, 1.0))
        self.render_mode = render_mode

        # Build categorical vocabularies from sapai_data
        self.pet_names = sorted(list(sapai_data.get("pets", {}).keys()))
        self.pet_to_idx = {name: i for i, name in enumerate(self.pet_names)}
        self.num_pets = len(self.pet_names)

        self.status_names = sorted(list(sapai_data.get("statuses", {}).keys()))
        self.status_to_idx = {name: i for i, name in enumerate(self.status_names)}
        self.num_statuses = len(self.status_names)

        self.food_names = sorted(list(sapai_data.get("foods", {}).keys()))
        self.food_to_idx = {name: i for i, name in enumerate(self.food_names)}
        self.num_foods = len(self.food_names)

        # Build tier mapping for turn-scaled random opponents
        self.pets_by_tier = defaultdict(list)
        for name in self.pet_names:
            pet_data = sapai_data.get("pets", {}).get(name, {})
            tier = pet_data.get("tier", 1)
            in_shop = "StandardPack" in pet_data.get("packs", [])  # Player's default pack
            if in_shop and isinstance(tier, int) and 1 <= tier <= 6:
                self.pets_by_tier[tier].append(name)

        # Rolling self-play snapshot pool: turn -> deque(maxlen=max_pool_size)
        self.max_pool_size = 100
        self.min_pool_snapshots = 10
        self.opponent_pool = defaultdict(lambda: deque(maxlen=self.max_pool_size))
        self.self_play_prob = 0.0        # Ramp up to 0.9 during training
        self.record_snapshots = True

        # ---- Feature Dimensions ----
        # Per-pet identity & stats: [one-hot pet, one-hot status, atk, hp, level, xp]
        self.pet_base_dim = self.num_pets + self.num_statuses + 4
        # Per-pet battle stats: [survived, dmg_dealt, dmg_taken, kills, attacks, triggers, summon_counts...]
        self.battle_stat_dim = 6 + self.num_pets
        self.team_slot_dim = self.pet_base_dim + self.battle_stat_dim

        # Shop pet slot: [pet_base_dim, frozen, cost]
        self.shop_pet_dim = self.pet_base_dim + 2
        # Shop food slot: [one-hot food, frozen, cost]
        self.shop_food_dim = self.num_foods + 2
        # Shop-wide modifiers: [tier, roll_cost, perm_atk_bonus, perm_hp_bonus]
        self.shop_global_dim = 4

        # Global scalars: [turn, gold, lives, wins, won, drew, lost]
        self.global_dim = 7

        self.obs_dim = (
            self.TEAM_SIZE * self.team_slot_dim              # Player team + battle stats
            + self.SHOP_PET_SLOTS * self.shop_pet_dim        # Shop pets
            + self.SHOP_FOOD_SLOTS * self.shop_food_dim      # Shop food
            + self.shop_global_dim                           # Shop-wide modifiers
            + self.TEAM_SIZE * self.team_slot_dim            # Opponent team + battle stats
            + self.global_dim                                # Global scalars
        )

        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(self.obs_dim,), dtype=np.float32
        )

        # ---- 75-Action Space Offsets ----
        self.END_TURN = 0
        self.ROLL = 1
        self.BUY_PET_START = 2
        self.BUY_PET_END = self.BUY_PET_START + (self.SHOP_PET_SLOTS * self.TEAM_SIZE)        # 32
        self.BUY_FOOD_START = self.BUY_PET_END
        self.BUY_FOOD_END = self.BUY_FOOD_START + (self.SHOP_FOOD_SLOTS * self.TEAM_SIZE)     # 42
        self.SELL_START = self.BUY_FOOD_END
        self.SELL_END = self.SELL_START + self.TEAM_SIZE                                      # 47
        self.FREEZE_START = self.SELL_END
        self.FREEZE_END = self.FREEZE_START + self.SHOP_PET_SLOTS + self.SHOP_FOOD_SLOTS      # 55
        self.MOVE_START = self.FREEZE_END

        self.move_pairs = [
            (src, dst)
            for src in range(self.TEAM_SIZE)
            for dst in range(self.TEAM_SIZE)
            if src != dst
        ]
        self.MOVE_END = self.MOVE_START + len(self.move_pairs)                                # 75
        self.action_space = spaces.Discrete(self.MOVE_END)

        # Internal state trackers
        self.player = None
        self.opponent_team = None       # Next opponent, never shown to the agent
        self.last_opponent_team = None  # Opponent of the previous battle (observed)
        self.last_survivors = None      # (own, enemy) pets left, None if it crashed
        self.battle_errors = 0          # Battles that crashed and were scored as draws
        self.last_battle_outcome = None  # "win", "draw", "loss", or None
        self.shop_actions_this_turn = 0
        self.free_actions_this_turn = 0
        self.prev_total_xp = 0

        # Battle stats keyed by id(pet) so they follow the pet on Move-and-Shift
        self.pet_battle_stats = {}
        self.opp_battle_stats = {}

    def set_shaping_weight(self, weight: float):
        """Updates the annealing multiplier alpha in [0.0, 1.0]."""
        self.shaping_weight = float(np.clip(weight, 0.0, 1.0))

    def set_self_play_prob(self, prob: float):
        """Sets probability [0.0, 1.0] of sampling from the past-self pool (e.g. 0.9)."""
        self.self_play_prob = float(np.clip(prob, 0.0, 1.0))

    def set_record_snapshots(self, enabled: bool):
        """Enables or pauses saving player teams into opponent_pool."""
        self.record_snapshots = bool(enabled)

    # ------------------------------------------------------------------
    # Gym API: reset / step
    # ------------------------------------------------------------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        # A new Player already has turn 1's gold and a rolled shop
        self.player = Player()

        self.opponent_team = None
        self.opponent_team = self._get_opponent_team()
        self.last_opponent_team = None
        self.last_survivors = None
        self.last_battle_outcome = None
        self.shop_actions_this_turn = 0
        self.free_actions_this_turn = 0
        self.prev_total_xp = 0
        self.pet_battle_stats = {}
        self.opp_battle_stats = {}

        return self._get_obs(), self._get_info()

    def step(self, action):
        action = int(action)
        mask = self.action_masks()

        # Safety fallback if an unmasked agent sends an illegal action or hits the action cap
        hit_action_cap = (
            self.shop_actions_this_turn >= self.MAX_SHOP_ACTIONS_PER_TURN
            and action != self.END_TURN
        )
        if not mask[action] or hit_action_cap:
            action = self.END_TURN
            guardrail_penalty = -0.05
        else:
            guardrail_penalty = 0.0

        reward = guardrail_penalty
        terminated = False
        truncated = False

        if action == self.END_TURN:
            battle_reward, terminated = self._execute_end_turn()
            reward += battle_reward
            self.shop_actions_this_turn = 0
            self.free_actions_this_turn = 0

        elif action == self.ROLL:
            self.player.roll()
            self.shop_actions_this_turn += 1

        elif self.BUY_PET_START <= action < self.BUY_PET_END:
            rel = action - self.BUY_PET_START
            s_idx = rel // self.TEAM_SIZE
            t_idx = rel % self.TEAM_SIZE
            pet_slots = self._get_shop_pet_slots()
            shop_slot = pet_slots[s_idx]
            target_pet = self.player.team.slots[t_idx].obj

            if self._is_empty_pet(target_pet):
                new_pet = shop_slot.obj
                self.player.buy_pet(shop_slot)
                # sapai uses the first empty slot; swap with the (empty) target
                # so that no other pet moves
                slots = self.player.team.slots
                new_idx = next(i for i, s in enumerate(slots) if s.obj is new_pet)
                slots[new_idx].obj, slots[t_idx].obj = slots[t_idx].obj, slots[new_idx].obj
            else:
                self.player.buy_combine(shop_slot, self.player.team.slots[t_idx])
            self.shop_actions_this_turn += 1

        elif self.BUY_FOOD_START <= action < self.BUY_FOOD_END:
            rel = action - self.BUY_FOOD_START
            f_idx = rel // self.TEAM_SIZE
            t_idx = rel % self.TEAM_SIZE
            food_slots = self._get_shop_food_slots()
            food_slot = food_slots[f_idx]
            if food_slot.obj.effect.get("target", {}).get("kind") in ("RandomFriend", "EachShopAnimal"):
                # sapai picks the targets itself (salad, sushi, pizza, canned food)
                self.player.buy_food(food_slot)
            else:
                self.player.buy_food(food_slot, self.player.team.slots[t_idx])
            self.shop_actions_this_turn += 1

        elif self.SELL_START <= action < self.SELL_END:
            t_idx = action - self.SELL_START
            pet = self.player.team.slots[t_idx].obj
            if not self._is_empty_pet(pet):
                self.pet_battle_stats.pop(id(pet), None)
                self.player.sell(self.player.team.slots[t_idx])
            self.shop_actions_this_turn += 1

        elif self.FREEZE_START <= action < self.FREEZE_END:
            rel = action - self.FREEZE_START
            if rel < self.SHOP_PET_SLOTS:
                slot = self._get_shop_pet_slots()[rel]
            else:
                slot = self._get_shop_food_slots()[rel - self.SHOP_PET_SLOTS]
            slot.frozen = not getattr(slot, "frozen", False)
            self.shop_actions_this_turn += 1
            self.free_actions_this_turn += 1
            reward -= self.FREE_ACTION_PENALTY

        elif self.MOVE_START <= action < self.MOVE_END:
            src, dst = self.move_pairs[action - self.MOVE_START]
            merged = self._handle_move_or_merge(src, dst)
            self.shop_actions_this_turn += 1
            if not merged:
                self.free_actions_this_turn += 1
                reward -= self.FREE_ACTION_PENALTY

        if not terminated and self.player.turn > self.max_turns:
            truncated = True

        return self._get_obs(), float(reward), terminated, truncated, self._get_info()

    # ------------------------------------------------------------------
    # Action Masking (75 bools)
    # ------------------------------------------------------------------
    def action_masks(self) -> np.ndarray:
        mask = np.zeros(self.action_space.n, dtype=bool)

        # Always allow End Turn
        mask[self.END_TURN] = True

        # Safety valve to stop infinite free loops (move/freeze)
        if self.shop_actions_this_turn >= self.MAX_SHOP_ACTIONS_PER_TURN:
            return mask

        gold = getattr(self.player, "gold", 0)
        roll_cost = getattr(self.player.shop, "roll_cost", 1)

        # Roll
        if gold >= roll_cost:
            mask[self.ROLL] = True

        pet_slots = self._get_shop_pet_slots()
        food_slots = self._get_shop_food_slots()

        # Buy Pet (6 x 5)
        for s_idx, slot in enumerate(pet_slots):
            if slot is None or slot.obj is None or self._is_empty_pet(slot.obj):
                continue
            cost = getattr(slot, "cost", 3)
            if gold < cost:
                continue
            for t_idx in range(self.TEAM_SIZE):
                target = self.player.team.slots[t_idx].obj
                if self._is_empty_pet(target) or self._can_merge(slot.obj, target):
                    mask[self.BUY_PET_START + s_idx * self.TEAM_SIZE + t_idx] = True

        # Buy Food (2 x 5)
        for f_idx, slot in enumerate(food_slots):
            if slot is None or slot.obj is None or getattr(slot.obj, "name", "food-none") == "food-none":
                continue
            cost = getattr(slot, "cost", 3)
            if gold < cost:
                continue
            is_non_targeted = slot.obj.name in NON_TARGETED_FOODS
            for t_idx in range(self.TEAM_SIZE):
                if is_non_targeted and t_idx != 0:
                    continue
                target = self.player.team.slots[t_idx].obj
                if not self._is_empty_pet(target):
                    mask[self.BUY_FOOD_START + f_idx * self.TEAM_SIZE + t_idx] = True

        # Sell Pet (5)
        for t_idx in range(self.TEAM_SIZE):
            if not self._is_empty_pet(self.player.team.slots[t_idx].obj):
                mask[self.SELL_START + t_idx] = True

        free_actions_left = self.free_actions_this_turn < self.MAX_FREE_ACTIONS_PER_TURN

        # Freeze / Unfreeze (6 pet + 2 food)
        for s_idx, slot in enumerate(pet_slots if free_actions_left else []):
            if slot is not None and slot.obj is not None and not self._is_empty_pet(slot.obj):
                mask[self.FREEZE_START + s_idx] = True
        for f_idx, slot in enumerate(food_slots if free_actions_left else []):
            if slot is not None and slot.obj is not None and getattr(slot.obj, "name", "food-none") != "food-none":
                mask[self.FREEZE_START + self.SHOP_PET_SLOTS + f_idx] = True

        # Move-and-Shift / Merge (20 ordered pairs)
        for m_idx, (src, dst) in enumerate(self.move_pairs):
            src_pet = self.player.team.slots[src].obj
            dst_pet = self.player.team.slots[dst].obj
            if not self._is_empty_pet(src_pet) and (
                free_actions_left or self._can_merge(src_pet, dst_pet)
            ):
                mask[self.MOVE_START + m_idx] = True

        return mask

    # ------------------------------------------------------------------
    # Observation Encoding
    # ------------------------------------------------------------------
    def _get_obs(self) -> np.ndarray:
        parts = []

        # 1. Player Team (5 slots)
        for i in range(self.TEAM_SIZE):
            pet = self.player.team.slots[i].obj
            parts.append(self._encode_team_slot(pet, self.pet_battle_stats))

        # 2. Shop Pet Slots (6)
        for slot in self._get_shop_pet_slots():
            vec = np.zeros(self.shop_pet_dim, dtype=np.float32)
            if slot is not None and slot.obj is not None and not self._is_empty_pet(slot.obj):
                vec[:self.pet_base_dim] = self._encode_pet_base(slot.obj)
                vec[self.pet_base_dim] = 1.0 if getattr(slot, "frozen", False) else 0.0
                vec[self.pet_base_dim + 1] = np.clip(getattr(slot, "cost", 3) / 10.0, 0.0, 1.0)
            parts.append(vec)

        # 3. Shop Food Slots (2)
        for slot in self._get_shop_food_slots():
            vec = np.zeros(self.shop_food_dim, dtype=np.float32)
            if slot is not None and slot.obj is not None:
                f_name = getattr(slot.obj, "name", "food-none")
                f_idx = self.food_to_idx.get(f_name)
                if f_idx is not None:
                    vec[f_idx] = 1.0
                    vec[self.num_foods] = 1.0 if getattr(slot, "frozen", False) else 0.0
                    vec[self.num_foods + 1] = np.clip(getattr(slot, "cost", 3) / 10.0, 0.0, 1.0)
            parts.append(vec)

        # 4. Shop-Wide Modifiers
        shop_global = np.array([
            np.clip(getattr(self.player.shop, "tier", 1) / 6.0, 0.0, 1.0),
            np.clip(getattr(self.player.shop, "roll_cost", 1) / 5.0, 0.0, 1.0),
            np.clip(getattr(self.player.shop, "attack_bonus", 0) / 50.0, 0.0, 1.0),
            np.clip(getattr(self.player.shop, "health_bonus", 0) / 50.0, 0.0, 1.0),
        ], dtype=np.float32)
        parts.append(shop_global)

        # 5. Opponent's Most Recent Team (5 slots)
        for i in range(self.TEAM_SIZE):
            pet = self.last_opponent_team.slots[i].obj if self.last_opponent_team else None
            parts.append(self._encode_team_slot(pet, self.opp_battle_stats))

        # 6. Global Scalars
        outcome_win = 1.0 if self.last_battle_outcome == "win" else 0.0
        outcome_draw = 1.0 if self.last_battle_outcome == "draw" else 0.0
        outcome_loss = 1.0 if self.last_battle_outcome == "loss" else 0.0
        global_vec = np.array([
            np.clip(self.player.turn / self.max_turns, 0.0, 1.0),
            np.clip(self.player.gold / 20.0, 0.0, 1.0),
            np.clip(self.player.lives / 10.0, 0.0, 1.0),
            np.clip(self.player.wins / 10.0, 0.0, 1.0),
            outcome_win,
            outcome_draw,
            outcome_loss,
        ], dtype=np.float32)
        parts.append(global_vec)

        return np.concatenate(parts, axis=0)

    def _encode_pet_base(self, pet) -> np.ndarray:
        vec = np.zeros(self.pet_base_dim, dtype=np.float32)
        if self._is_empty_pet(pet):
            return vec

        p_idx = self.pet_to_idx.get(pet.name)
        if p_idx is not None:
            vec[p_idx] = 1.0

        # sapai stores the status as a string; "none" is not in the vocabulary
        s_idx = self.status_to_idx.get(getattr(pet, "status", "none"))
        if s_idx is not None:
            vec[self.num_pets + s_idx] = 1.0

        offset = self.num_pets + self.num_statuses
        vec[offset] = np.clip(pet.attack / 50.0, 0.0, 1.0)
        vec[offset + 1] = np.clip(pet.health / 50.0, 0.0, 1.0)
        vec[offset + 2] = np.clip(pet.level / 3.0, 0.0, 1.0)
        vec[offset + 3] = np.clip(getattr(pet, "experience", 0) / 3.0, 0.0, 1.0)
        return vec

    def _encode_team_slot(self, pet, stats_dict) -> np.ndarray:
        base = self._encode_pet_base(pet)
        battle_vec = np.zeros(self.battle_stat_dim, dtype=np.float32)
        if not self._is_empty_pet(pet):
            stats = stats_dict.get(id(pet))
            if stats is not None:
                battle_vec = stats
        return np.concatenate([base, battle_vec], axis=0)

    # ------------------------------------------------------------------
    # Battle & Turn Execution
    # ------------------------------------------------------------------
    def _execute_end_turn(self):
        shaping_reward = self._end_shopping()

        # Save a snapshot of the player's current team into this turn's pool
        if self.record_snapshots and any(
            not self._is_empty_pet(slot.obj) for slot in self.player.team.slots
        ):
            self.opponent_pool[self.player.turn].append(copy.deepcopy(self.player.team))

        fight = self._run_battle(self.player.team, self.opponent_team)
        core_reward = self._apply_battle(fight, self.opponent_team)
        terminated = False

        # Terminal run completion rewards
        if self.player.wins >= 10:
            core_reward += 5.0
            terminated = True
        elif self.player.lives <= 0:
            core_reward -= 5.0
            terminated = True
        else:
            self._start_next_turn()
            self.opponent_team = self._get_opponent_team()

        total_reward = core_reward + (self.shaping_weight * shaping_reward)
        return total_reward, terminated

    def _end_shopping(self) -> float:
        """Runs end-of-turn abilities and returns the shaping reward."""
        # ---- Pre-battle annealed shaping ----
        shaping_reward = 0.0

        # 1. Unspent gold penalty
        leftover_gold = max(0, getattr(self.player, "gold", 0))
        shaping_reward -= 0.02 * leftover_gold

        # 2. Early-turn empty slot penalty (turns 1-3 only)
        if self.player.turn <= 3:
            empty_slots = sum(
                1 for i in range(self.TEAM_SIZE)
                if self._is_empty_pet(self.player.team.slots[i].obj)
            )
            shaping_reward -= 0.05 * empty_slots

        # 3. Team level / XP progress delta
        curr_total_xp = self._get_total_team_xp()
        delta_xp = curr_total_xp - self.prev_total_xp
        if delta_xp > 0:
            shaping_reward += 0.05 * delta_xp
        self.prev_total_xp = curr_total_xp

        # End-of-turn abilities fire after shopping, before the battle
        self.player.end_turn()
        return shaping_reward

    def _run_battle(self, team0, team1) -> dict:
        """Lets copies of two teams fight. The winner is 0, 1 or 2 for a draw."""
        battle = Battle(copy.deepcopy(team0), copy.deepcopy(team1))
        # Battle fights on its own copies; keep them to see who survives
        fighters = [[slot.obj for slot in t.slots] for t in (battle.t0, battle.t1)]
        crashed = False
        try:
            winner = battle.battle()
        except Exception as e:
            # Keep long training runs alive, but never hide an engine bug
            crashed = True
            winner = 2  # Treat as a draw
            self.battle_errors += 1
            warnings.warn(
                f"sapai battle crashed ({e!r}), scored as a draw.\n"
                f"{team0}\n{team1}",
                RuntimeWarning,
            )
        return {
            "battle": battle,
            "fighters": fighters,
            "winner": winner,
            "crashed": crashed,
        }

    def _apply_battle(self, fight, opponent_team, side: int = 0) -> float:
        """
        Updates wins, lives and everything the agent sees about the last battle.
        side is the player's team in the battle, 0 or 1. Returns the core reward.
        """
        battle, winner = fight["battle"], fight["winner"]
        teams_after = (battle.t0, battle.t1)
        other = 1 - side

        # Record per-pet battle stats (keyed by live pet object ID)
        p_team_live = [slot.obj for slot in self.player.team.slots]
        o_team_live = [slot.obj for slot in opponent_team.slots]
        self._update_battle_stats(
            battle, p_team_live, fight["fighters"][side], self.pet_battle_stats, team_idx=side
        )
        self._update_battle_stats(
            battle, o_team_live, fight["fighters"][other], self.opp_battle_stats, team_idx=other
        )

        # ---- Core Rewards (always active) ----
        core_reward = 0.0

        if winner == side:  # Player won
            self.player.wins += 1
            self.last_battle_outcome = "win"
            core_reward += 1.0
        elif winner == other:  # Opponent won
            self.player.lives -= 1
            self.last_battle_outcome = "loss"
            core_reward -= 1.0
        else:  # Draw
            self.last_battle_outcome = "draw"

        # Surviving pet differential: ranges from -0.5 to +0.5
        self.last_survivors = None
        if not fight["crashed"]:
            my_survivors = self._count_survivors(teams_after[side])
            opp_survivors = self._count_survivors(teams_after[other])
            self.last_survivors = (my_survivors, opp_survivors)
            core_reward += 0.1 * (my_survivors - opp_survivors)

        self.last_opponent_team = opponent_team
        return core_reward

    def _start_next_turn(self):
        # sapai expects True (win), False (loss) or None (draw)
        won = {"win": True, "loss": False}.get(self.last_battle_outcome)
        self.player.start_turn(won)

    def _parse_slot_str(self, slot_str: str):
        """Parses '< Slot pet-ant 2-1 none 1-0 >' into a dict, or None if EMPTY."""
        if not isinstance(slot_str, str) or "EMPTY" in slot_str:
            return None
        m = SLOT_RE.search(slot_str)
        if not m:
            return None
        return {
            "name": m.group(1),
            "attack": int(m.group(2)),
            "health": int(m.group(3)),
            "status": m.group(4),
            "level": int(m.group(5)),
            "xp": int(m.group(6)),
        }

    def _update_battle_stats(self, battle, live_pets, fighters, target_dict, team_idx: int):
        """
        Diffs consecutive snapshots in battle.battle_history (e.g. 'init', 'start',
        'attack 0', 'attack 1', ...) to populate per-pet telemetry keyed by id(live_pet):
          vec[0]: survived (0 or 1)
          vec[1]: damage_dealt / 50.0
          vec[2]: damage_taken / 50.0
          vec[3]: kills / 5.0
          vec[4]: attacks_made / 10.0
          vec[5]: ability_triggers / 10.0 (approx from stat/status/summon deltas)
          vec[6 : 6 + num_pets]: summon_counts[pet_idx] / 5.0
        """
        target_dict.clear()

        # Initialize output vectors for each live pet slot
        slot_vecs = []
        for i, live_pet in enumerate(live_pets):
            if self._is_empty_pet(live_pet):
                slot_vecs.append(None)
                continue
            vec = np.zeros(self.battle_stat_dim, dtype=np.float32)
            team_after = battle.t0 if team_idx == 0 else battle.t1
            if fighters[i].health > 0 and team_after.check_friend(fighters[i]):
                vec[0] = 1.0  # survived
            target_dict[id(live_pet)] = vec
            slot_vecs.append(vec)

        history = getattr(battle, "battle_history", {}) or {}
        if not isinstance(history, dict) or not history:
            return

        # Keep Python 3.7+ insertion order: init -> start -> attack 0 -> attack 1 -> ...
        phases = list(history.items())
        opp_idx = 1 - team_idx

        # Track raw counts by initial team slot index (0..4)
        raw = [
            {
                "dmg_dealt": 0.0,
                "dmg_taken": 0.0,
                "kills": 0.0,
                "attacks": 0.0,
                "triggers": 0.0,
                "summons": {},
            }
            for _ in range(self.TEAM_SIZE)
        ]

        prev_my = None
        prev_opp = None

        for phase_name, snapshot in phases:
            if not isinstance(snapshot, (list, tuple)) or len(snapshot) < 2:
                continue

            curr_my = [self._parse_slot_str(s) for s in snapshot[team_idx][:self.TEAM_SIZE]]
            curr_opp = [self._parse_slot_str(s) for s in snapshot[opp_idx][:self.TEAM_SIZE]]

            if prev_my is not None and prev_opp is not None:
                is_attack_phase = str(phase_name).startswith("attack")

                # Detect frontliner attacks on attack phases
                if is_attack_phase:
                    my_front = next((i for i, p in enumerate(prev_my) if p is not None), None)
                    opp_front = next((i for i, p in enumerate(prev_opp) if p is not None), None)

                    if my_front is not None and opp_front is not None:
                        raw[my_front]["attacks"] += 1.0
                        dmg_out = float(prev_my[my_front]["attack"])
                        raw[my_front]["dmg_dealt"] += dmg_out

                        # Check if opponent frontliner fainted this phase
                        opp_after = curr_opp[opp_front]
                        if opp_after is None or opp_after["health"] <= 0:
                            raw[my_front]["kills"] += 1.0

                # Track damage taken & summons by diffing each slot
                for i in range(self.TEAM_SIZE):
                    p_before = prev_my[i]
                    p_after = curr_my[i]

                    if p_before is not None and p_after is not None and p_before["name"] == p_after["name"]:
                        # Same pet stayed in slot: check health drop
                        hp_drop = p_before["health"] - p_after["health"]
                        if hp_drop > 0:
                            raw[i]["dmg_taken"] += float(hp_drop)
                        # Stat gain / status change suggests an ability trigger
                        elif p_after["attack"] > p_before["attack"] or p_after["health"] > p_before["health"]:
                            raw[i]["triggers"] += 1.0

                    elif p_before is not None and p_after is None:
                        # Pet fainted / left slot
                        raw[i]["dmg_taken"] += float(p_before["health"])

                    elif p_before is not None and p_after is not None and p_before["name"] != p_after["name"]:
                        # Original pet fainted and a new pet was summoned into its slot
                        raw[i]["dmg_taken"] += float(p_before["health"])
                        raw[i]["triggers"] += 1.0
                        s_name = p_after["name"]
                        if s_name in self.pet_to_idx:
                            raw[i]["summons"][s_name] = raw[i]["summons"].get(s_name, 0.0) + 1.0

            prev_my = curr_my
            prev_opp = curr_opp

        # Normalize and write into the live pet vectors
        for i, vec in enumerate(slot_vecs):
            if vec is None:
                continue
            s = raw[i]
            vec[1] = np.clip(s["dmg_dealt"] / 50.0, 0.0, 1.0)
            vec[2] = np.clip(s["dmg_taken"] / 50.0, 0.0, 1.0)
            vec[3] = np.clip(s["kills"] / 5.0, 0.0, 1.0)
            vec[4] = np.clip(s["attacks"] / 10.0, 0.0, 1.0)
            vec[5] = np.clip(s["triggers"] / 10.0, 0.0, 1.0)
            for s_name, count in s["summons"].items():
                idx = self.pet_to_idx[s_name]
                vec[6 + idx] = np.clip(count / 5.0, 0.0, 1.0)

    # ------------------------------------------------------------------
    # Helpers: Shop Slots, Move-and-Shift, Merging, Reward & Opponent
    # ------------------------------------------------------------------
    def _get_total_team_xp(self) -> int:
        """Computes cumulative XP across the team (Lv1=0, Lv2=2, Lv3=5 + current xp)."""
        total = 0
        for i in range(self.TEAM_SIZE):
            pet = self.player.team.slots[i].obj
            if self._is_empty_pet(pet):
                continue
            level = getattr(pet, "level", 1)
            xp = getattr(pet, "experience", 0)
            base_xp = 0 if level == 1 else (2 if level == 2 else 5)
            total += base_xp + xp
        return total

    def _count_survivors(self, team_after) -> int:
        """Counts pets still alive (health > 0) after a battle."""
        count = 0
        for i in range(self.TEAM_SIZE):
            pet = team_after.slots[i].obj
            if not self._is_empty_pet(pet) and pet.health > 0:
                count += 1
        return count

    def _get_shop_pet_slots(self):
        # Includes the extra higher-tier pet offered after a level-up
        slots = [
            s for s in self.player.shop.slots
            if getattr(s, "slot_type", "") in ("pet", "levelup")
        ]
        while len(slots) < self.SHOP_PET_SLOTS:
            slots.append(None)
        return slots[:self.SHOP_PET_SLOTS]

    def _get_shop_food_slots(self):
        slots = [s for s in self.player.shop.slots if getattr(s, "slot_type", "") == "food"]
        while len(slots) < self.SHOP_FOOD_SLOTS:
            slots.append(None)
        return slots[:self.SHOP_FOOD_SLOTS]

    def _is_empty_pet(self, pet) -> bool:
        return pet is None or getattr(pet, "name", "pet-none") == "pet-none"

    def _can_merge(self, pet_a, pet_b) -> bool:
        if self._is_empty_pet(pet_a) or self._is_empty_pet(pet_b):
            return False
        return pet_a.name == pet_b.name and pet_a.level < 3 and pet_b.level < 3

    def _handle_move_or_merge(self, src: int, dst: int) -> bool:
        """Returns True if the pets were merged, False if src was moved."""
        src_pet = self.player.team.slots[src].obj
        dst_pet = self.player.team.slots[dst].obj
        if self._can_merge(src_pet, dst_pet):
            self.pet_battle_stats.pop(id(src_pet), None)
            # combine keeps its first pet, so the result stays in dst
            self.player.combine(self.player.team.slots[dst], self.player.team.slots[src])
            return True
        self._move_and_shift(src, dst)
        return False

    def _move_and_shift(self, src: int, dst: int):
        if src == dst:
            return
        pets = [self.player.team.slots[i].obj for i in range(self.TEAM_SIZE)]
        moving = pets.pop(src)
        pets.insert(dst, moving)
        for i in range(self.TEAM_SIZE):
            self.player.team.slots[i].obj = pets[i]

    def _get_opponent_team(self) -> Team:
        turn = self.player.turn
        pool = self.opponent_pool[turn]

        # 90% self-play (when self_play_prob=0.9) once the turn's pool has >= 10 snapshots
        if (
            len(pool) >= self.min_pool_snapshots
            and random.random() < self.self_play_prob
        ):
            return copy.deepcopy(random.choice(list(pool)))

        return self._generate_random_team(turn)

    def _set_pet_level(self, pet, level: int):
        """Raises a pet's level, adding the stats its merges would have given."""
        bonus = self.LEVEL_STAT_BONUS[level] - self.LEVEL_STAT_BONUS[pet.level]
        pet._attack += bonus
        pet._health += bonus
        pet.level = level

    def _sample_random_pet_level(self, turn: int) -> int:
        """Samples a pet level with smooth scaling past turn 7."""
        if turn <= 2:
            return 1
        if turn <= 6:
            # Linearly ramp Level 2 chance: 15% at turn 3 -> 35% at turn 6
            p_lv2 = 0.15 + (turn - 3) * (0.20 / 3.0)
            return 2 if random.random() < p_lv2 else 1

        # Turns 7+: continuously shift probability into Lv2 and Lv3
        p_lv3 = min(0.65, 0.15 + 0.06 * (turn - 7))
        p_lv1 = max(0.05, 0.35 - 0.04 * (turn - 7))
        p_lv2 = max(0.0, 1.0 - p_lv1 - p_lv3)
        return random.choices([1, 2, 3], weights=[p_lv1, p_lv2, p_lv3])[0]

    def _generate_random_team(self, turn: int) -> Team:
        # Team size scales with turn
        if turn == 1:
            size = random.choice([2, 3])
        elif turn == 2:
            size = random.choice([3, 4])
        else:
            size = random.choice([4, 5, 5])

        # Unlocked max tier follows shop progression
        max_tier = min(6, (turn + 1) // 2)
        prev_max_tier = min(6, turn // 2) if turn > 1 else 0
        is_new_tier_turn = turn > 1 and max_tier > prev_max_tier

        # Build candidate pool weighted toward higher tiers + spike on newly reached tier
        candidates = []
        weights = []
        tier_exponent = 1.0 + min(1.5, max(0, turn - 2) * 0.15)
        for t in range(1, max_tier + 1):
            base_w = float(t ** tier_exponent)
            if is_new_tier_turn and t == max_tier:
                base_w *= 6.0  # Spike newly unlocked tier on odd unlock turns (3, 5, 7, 9, 11)
            for name in self.pets_by_tier.get(t, []):
                candidates.append(name)
                weights.append(base_w)

        if not candidates:
            return Team(["ant"])

        # Carry over pets heavily from previous turn's opponent team
        pets = []
        if self.opponent_team is not None and turn > 1:
            retention_prob = 0.70 if is_new_tier_turn else 0.85
            for i in range(self.TEAM_SIZE):
                prev_pet = self.opponent_team.slots[i].obj
                if not self._is_empty_pet(prev_pet) and random.random() < retention_prob:
                    carried = copy.deepcopy(prev_pet)
                    # Small chance for carried-over pets to level up naturally
                    if turn >= 3 and getattr(carried, "level", 1) < 3:
                        lvl_up_chance = 0.15 if turn < 7 else min(0.35, 0.15 + 0.03 * (turn - 7))
                        if random.random() < lvl_up_chance:
                            self._set_pet_level(carried, carried.level + 1)
                    pets.append(carried)
                    if len(pets) >= size:
                        break

        # Fill any remaining open slots from the weighted candidate pool
        num_needed = size - len(pets)
        if num_needed > 0:
            chosen_names = random.choices(candidates, weights=weights, k=num_needed)
            for name in chosen_names:
                pet = Pet(name)
                lvl = self._sample_random_pet_level(turn)
                self._set_pet_level(pet, lvl)
                pets.append(pet)

        return Team(pets)

    def _get_info(self) -> dict:
        return {
            "turn": self.player.turn,
            "wins": self.player.wins,
            "lives": self.player.lives,
            "gold": getattr(self.player, "gold", 0),
        }