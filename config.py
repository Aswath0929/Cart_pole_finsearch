"""Configuration values for training a DQN agent on CartPole-v1.

Keeping hyperparameters in one place makes the experiment easier to explain,
repeat, and tune. The defaults below are intentionally conservative: they are
fast enough for a mid-term project while still showing clear DQN learning.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class DQNConfig:
    """Hyperparameters used by the replay buffer, DQN agent, and trainer."""

    # Discount factor in the Bellman target. A value close to 1 means the agent
    # cares strongly about future balance, not only the immediate reward.
    gamma: float = 0.99

    # Epsilon controls exploration. At the start, the agent acts mostly at
    # random to discover useful transitions. Over time, epsilon decays so the
    # agent increasingly exploits the Q-network's best-known actions.
    epsilon_start: float = 1.0
    epsilon_end: float = 0.01
    epsilon_decay: float = 0.995

    # Optimizer and training parameters for the neural Q-function.
    learning_rate: float = 0.001
    batch_size: int = 64

    # Replay memory capacity. A large enough buffer breaks correlations between
    # consecutive frames and lets the agent reuse older experience.
    buffer_size: int = 50_000

    # The target network is hard-synced after this many gradient updates.
    target_update_frequency: int = 250

    # Training duration. CartPole-v1 episodes terminate at 500 steps, and this
    # many episodes is usually enough to observe strong learning on a laptop.
    num_episodes: int = 500
    max_steps_per_episode: int = 500

    # Architecture and logging settings.
    hidden_units: tuple[int, int] = (64, 64)
    rolling_window: int = 40
    seed: int = 42


CONFIG = DQNConfig()
