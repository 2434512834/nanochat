"""Training-only PPO value network on the causal states predicting each action."""

import torch
import torch.nn.functional as F


class ActorCritic(torch.nn.Module):
    def __init__(self, actor, device):
        super().__init__()
        self.actor = actor
        # Zero initial values are identical across ranks and preserve the sampler RNG.
        with torch.device("meta"):
            self.critic = torch.nn.Linear(actor.config.n_embd, 1, dtype=torch.float32)
        self.critic.to_empty(device=device)
        torch.nn.init.zeros_(self.critic.weight)
        torch.nn.init.zeros_(self.critic.bias)

    def forward(self, inputs, targets, temperature, *, positions=None, chunk_size=0):
        states = self.actor(inputs, logits_mode="hidden")[0]
        if positions is None:
            active = targets != -100
            states = states[active]
            targets = targets[active]
        else:
            states = states.index_select(0, positions)
        if chunk_size:
            from .chunked_loss import chunked_action_logps
            logps = chunked_action_logps(self.actor._project_logits, states, targets, chunk_size, temperature)
        else:
            logits = self.actor._project_logits(states).float()
            logps = -F.cross_entropy(logits / temperature, targets, reduction="none")
        return logps, self.critic(states.float()).squeeze(-1)

    def restore_critic(self, state):
        """Restore locally within the stage's shared optimizer restore guard."""
        saved = state.pop("rlvr_critic", None)
        expected = self.critic.state_dict()
        valid = isinstance(saved, dict) and saved.keys() == expected.keys() and all(
            torch.is_tensor(value) and value.shape == expected[name].shape
            and value.dtype == expected[name].dtype and torch.isfinite(value).all()
            for name, value in saved.items()
        )
        if not valid:
            raise ValueError("Missing or invalid PPO critic on resume")
        self.critic.load_state_dict(saved)


def value_loss(prediction, previous, returns, clip):
    limited = previous + (prediction - previous).clamp(-clip, clip)
    return .5 * torch.maximum((prediction - returns).square(), (limited - returns).square())
