"""
Q-networks for the Super Auto Pets environment.

Both take the flat observation and return one Q-value per action, so they can
be trained and evaluated in exactly the same way.
"""
import torch
import torch.nn as nn


# ----------------------------------------------------------------------
# 1. MLP: treats the observation as one long vector
# ----------------------------------------------------------------------
class QNetwork(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.config = {"obs_dim": obs_dim, "act_dim": act_dim, "hidden_dim": hidden_dim}
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, act_dim),
        )

    @classmethod
    def from_env(cls, env):
        return cls(env.obs_dim, int(env.action_space.n))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ----------------------------------------------------------------------
# 2. Attention: treats every slot as a token
# ----------------------------------------------------------------------
class PairScorer(nn.Module):
    """Scores every (source, target) pair of tokens, such as shop pet -> team slot."""

    def __init__(self, d_model: int):
        super().__init__()
        self.source = nn.Linear(d_model, d_model)
        self.target = nn.Linear(d_model, d_model)
        self.score = nn.Linear(d_model, 1)

    def forward(self, sources, targets):
        # (batch, sources, 1, d) + (batch, 1, targets, d)
        pairs = self.source(sources).unsqueeze(2) + self.target(targets).unsqueeze(1)
        return self.score(torch.relu(pairs)).squeeze(-1)


class AttentionQNetwork(nn.Module):
    """
    Tokens: 5 team slots, 6 shop pets, 2 shop foods, 5 opponent slots and one
    for the general game state. A transformer encoder lets them exchange
    information. There is no causal mask, as everything is visible at once.

    The same pet encoder is used everywhere, so a pet only has to be learned
    once. Team and opponent slots have position embeddings, because the order
    matters in battle. Shop slots don't, because their order has no meaning.

    Actions are scored from the tokens that they involve.
    """

    def __init__(
        self,
        team_size: int,
        shop_pets: int,
        shop_foods: int,
        pet_dim: int,
        battle_dim: int,
        food_dim: int,
        shop_global_dim: int,
        global_dim: int,
        d_model: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
    ):
        super().__init__()
        self.config = {k: v for k, v in locals().items() if k not in ("self", "__class__")}
        self.team_size = team_size
        self.shop_pets = shop_pets
        self.shop_foods = shop_foods
        self.pet_dim = pet_dim

        # Parts of the flat observation, in the order of SuperAutoPetsEnv._get_obs
        team_dim = team_size * (pet_dim + battle_dim)
        self.sections = [
            team_dim,
            shop_pets * (pet_dim + 2),
            shop_foods * food_dim,
            shop_global_dim,
            team_dim,
            global_dim,
        ]
        self.obs_dim = sum(self.sections)

        # Token embeddings
        self.pet_encoder = nn.Linear(pet_dim, d_model)
        self.battle_encoder = nn.Linear(battle_dim, d_model, bias=False)
        self.offer_encoder = nn.Linear(2, d_model, bias=False)  # Frozen and cost
        self.food_encoder = nn.Linear(food_dim, d_model)
        self.global_encoder = nn.Linear(shop_global_dim + global_dim, d_model)
        self.position = nn.Parameter(torch.randn(team_size, d_model) * 0.02)
        # Own team, shop pets, shop foods, opponent
        self.kind = nn.Parameter(torch.randn(4, d_model) * 0.02)

        layer = nn.TransformerEncoderLayer(
            d_model,
            num_heads,
            dim_feedforward=2 * d_model,
            dropout=0.0,  # Q-learning targets should not be random
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers, norm=nn.LayerNorm(d_model), enable_nested_tensor=False
        )

        # Action scores
        self.end_and_roll = nn.Linear(d_model, 2)
        self.buy_pet = PairScorer(d_model)
        self.buy_food = PairScorer(d_model)
        self.sell = nn.Linear(d_model, 1)
        self.freeze = nn.Linear(d_model, 1)
        self.move = PairScorer(d_model)
        # Moves are all ordered pairs of different team slots
        self.register_buffer(
            "move_pairs", ~torch.eye(team_size, dtype=torch.bool), persistent=False
        )

    @classmethod
    def from_env(cls, env):
        return cls(
            team_size=env.TEAM_SIZE,
            shop_pets=env.SHOP_PET_SLOTS,
            shop_foods=env.SHOP_FOOD_SLOTS,
            pet_dim=env.pet_base_dim,
            battle_dim=env.battle_stat_dim,
            food_dim=env.shop_food_dim,
            shop_global_dim=env.shop_global_dim,
            global_dim=env.global_dim,
        )

    def _encode_team(self, x, kind):
        slots = x.unflatten(1, (self.team_size, -1))
        return (
            self.pet_encoder(slots[..., : self.pet_dim])
            + self.battle_encoder(slots[..., self.pet_dim :])
            + self.position
            + self.kind[kind]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        team, pets, foods, shop_info, opponent, info = x.split(self.sections, dim=1)
        pets = pets.unflatten(1, (self.shop_pets, -1))
        foods = foods.unflatten(1, (self.shop_foods, -1))

        tokens = torch.cat(
            [
                self._encode_team(team, 0),
                self.pet_encoder(pets[..., : self.pet_dim])
                + self.offer_encoder(pets[..., self.pet_dim :])
                + self.kind[1],
                self.food_encoder(foods) + self.kind[2],
                self._encode_team(opponent, 3),
                self.global_encoder(torch.cat([shop_info, info], dim=1)).unsqueeze(1),
            ],
            dim=1,
        )
        tokens = self.encoder(tokens)
        team, pets, foods, _, state = tokens.split(
            [self.team_size, self.shop_pets, self.shop_foods, self.team_size, 1], dim=1
        )

        # Same order as the actions of SuperAutoPetsEnv
        return torch.cat(
            [
                self.end_and_roll(state).flatten(1),
                self.buy_pet(pets, team).flatten(1),
                self.buy_food(foods, team).flatten(1),
                self.sell(team).flatten(1),
                self.freeze(torch.cat([pets, foods], dim=1)).flatten(1),
                self.move(team, team)[:, self.move_pairs],
            ],
            dim=1,
        )


# ----------------------------------------------------------------------
# 3. Checkpoints
# ----------------------------------------------------------------------
NETWORKS = {"mlp": QNetwork, "attention": AttentionQNetwork}


# 1: battle stats (except survival), shop tier and shop bonuses never changed
# 2: all inputs work
INPUTS_VERSION = 2


@torch.no_grad()
def convert_old_inputs(q_net):
    """
    Makes a network that was trained with version 1 of the inputs ignore those
    that never changed, so that it plays like before. Their weights were never
    trained. They become 0, from where they can be learned in further training.
    """
    if isinstance(q_net, AttentionQNetwork):
        first = q_net.global_encoder
        tier = 0
        q_net.battle_encoder.weight[:, 1:] = 0
    else:
        first = q_net.net[0]
        pet, battle, team = 104, 96, 5  # Layout of the observation in version 1
        slot = pet + battle
        tier = team * slot + 6 * (pet + 2) + 2 * 20
        if first.in_features != tier + 4 + team * slot + 7:
            return  # Not made for this environment
        for start in [0, tier + 4]:  # Own team and opponent
            for i in range(team):
                begin = start + i * slot + pet
                first.weight[:, begin + 1 : begin + battle] = 0
    first.bias += first.weight[:, tier] / 6  # The tier always was 1 of 6
    first.weight[:, tier] = 0
    first.weight[:, tier + 2 : tier + 4] = 0  # Attack and health bonus


def save_network(q_net, path):
    network = next(name for name, cls in NETWORKS.items() if type(q_net) is cls)
    torch.save(
        {
            "network": network,
            "inputs": INPUTS_VERSION,
            "config": q_net.config,
            "weights": q_net.state_dict(),
        },
        path,
    )


def load_network(path):
    """Loads any checkpoint, including older ones that only contain MLP weights."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if "network" in checkpoint:
        q_net = NETWORKS[checkpoint["network"]](**checkpoint["config"])
        weights = checkpoint["weights"]
    else:
        weights = checkpoint
        hidden_dim, obs_dim = weights["net.0.weight"].shape
        q_net = QNetwork(obs_dim, weights["net.8.weight"].shape[0], hidden_dim)
    q_net.load_state_dict(weights)
    if "network" not in checkpoint or checkpoint.get("inputs", 1) < 2:
        convert_old_inputs(q_net)
    return q_net.eval()
