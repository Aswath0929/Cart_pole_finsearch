"""Replay buffer for Deep Q-Learning.

DQN does not train only on the most recent transition. Instead, it stores past
experience and samples random minibatches from that memory. This is called
experience replay, and it improves stability because neural networks train
better on data that is closer to independent and identically distributed.
"""

from collections import deque
import random
from typing import Deque, Tuple

import numpy as np


Transition = Tuple[np.ndarray, int, float, np.ndarray, bool]


class ReplayBuffer:
    """Fixed-capacity FIFO memory for transitions.

    Each transition has the form:
        (state, action, reward, next_state, done)

    When the buffer reaches capacity, the oldest transitions are automatically
    discarded. Uniform random sampling gives every stored transition the same
    chance of being replayed during learning.
    """

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("ReplayBuffer capacity must be positive.")
        self.capacity = capacity
        self._buffer: Deque[Transition] = deque(maxlen=capacity)

    def record(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """Store one environment transition."""

        transition = (
            np.asarray(state, dtype=np.float32),
            int(action),
            float(reward),
            np.asarray(next_state, dtype=np.float32),
            bool(done),
        )
        self._buffer.append(transition)

    def sample_batch(self, batch_size: int) -> tuple[np.ndarray, ...]:
        """Return a uniformly sampled minibatch as NumPy arrays."""

        if batch_size > len(self._buffer):
            raise ValueError(
                f"Cannot sample batch_size={batch_size} from buffer with "
                f"{len(self._buffer)} transitions."
            )

        batch = random.sample(self._buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        return (
            np.stack(states).astype(np.float32),
            np.asarray(actions, dtype=np.int32),
            np.asarray(rewards, dtype=np.float32),
            np.stack(next_states).astype(np.float32),
            np.asarray(dones, dtype=np.float32),
        )

    def __len__(self) -> int:
        """Current number of stored transitions."""

        return len(self._buffer)
