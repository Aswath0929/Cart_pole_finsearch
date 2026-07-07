"""Deep Q-Network agent for CartPole-v1.

The agent approximates the action-value function Q(s, a) with a neural network.
For CartPole, the state is a 4-value vector and there are two discrete actions,
so the network maps a state to two Q-values: one for pushing left and one for
pushing right.
"""

from __future__ import annotations

import random

import keras
from keras import layers
import numpy as np

from config import DQNConfig
from replay_buffer import ReplayBuffer


class DQNAgent:
    """DQN agent with a main Q-network and a separate target network."""

    def __init__(
        self,
        state_size: int,
        action_size: int,
        config: DQNConfig,
        replay_buffer: ReplayBuffer,
    ) -> None:
        self.state_size = state_size
        self.action_size = action_size
        self.config = config
        self.replay_buffer = replay_buffer
        self.training_steps = 0

        # The main network is updated every time learn() runs. It is the model
        # used to choose greedy actions and estimate Q(state, action).
        self.q_network = self._build_network()

        # The target network has the same architecture but changes more slowly.
        # If the same network produced both current predictions and future
        # targets, the target would move every gradient step, which can make DQN
        # unstable. Periodic hard copies make the Bellman target less noisy.
        self.target_network = self._build_network()
        self.update_target_network()

    def _build_network(self) -> keras.Model:
        """Create a small MLP that outputs one Q-value per action."""

        inputs = keras.Input(shape=(self.state_size,), name="state")
        x = layers.Dense(self.config.hidden_units[0], activation="relu")(inputs)
        x = layers.Dense(self.config.hidden_units[1], activation="relu")(x)

        # Linear output is important: Q-values are unbounded real numbers, not
        # probabilities. The largest output is the action the agent currently
        # believes has the highest long-term return.
        outputs = layers.Dense(self.action_size, activation="linear", name="q_values")(x)

        model = keras.Model(inputs=inputs, outputs=outputs, name="cartpole_dqn")
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.config.learning_rate),
            loss="mse",
        )
        return model

    def act(self, state: np.ndarray, epsilon: float) -> int:
        """Choose an action using epsilon-greedy exploration.

        With probability epsilon, the agent explores by selecting a random
        action. Otherwise, it exploits what it has learned by selecting the
        action with the highest predicted Q-value.
        """

        if random.random() < epsilon:
            return random.randrange(self.action_size)

        state_batch = np.expand_dims(np.asarray(state, dtype=np.float32), axis=0)
        q_values = self.q_network.predict(state_batch, verbose=0)[0]
        return int(np.argmax(q_values))

    def learn(self) -> float | None:
        """Sample replay memory and train the main Q-network once.

        DQN uses the Bellman equation:

            target = reward + gamma * max_a' Q_target(next_state, a') * (1 - done)

        If done is true, there is no future state to value, so the future term is
        removed. The model is trained so Q(state, action) moves toward this
        target while Q-values for actions not taken are left unchanged.
        """

        if len(self.replay_buffer) < self.config.batch_size:
            return None

        states, actions, rewards, next_states, dones = self.replay_buffer.sample_batch(
            self.config.batch_size
        )

        # Predict future values with the target network. Taking max over the
        # action dimension implements the "best next action" term in Q-learning.
        next_q_values = self.target_network.predict(next_states, verbose=0)
        max_next_q_values = np.max(next_q_values, axis=1)
        bellman_targets = rewards + (
            self.config.gamma * max_next_q_values * (1.0 - dones)
        )

        # Start from the current predictions and replace only the Q-value for
        # the action actually taken in each sampled transition. This creates a
        # supervised target matrix with shape (batch_size, action_size).
        target_q_values = self.q_network.predict(states, verbose=0)
        batch_indices = np.arange(self.config.batch_size)
        target_q_values[batch_indices, actions] = bellman_targets

        history = self.q_network.fit(states, target_q_values, epochs=1, verbose=0)
        loss = float(history.history["loss"][0])

        self.training_steps += 1
        if self.training_steps % self.config.target_update_frequency == 0:
            self.update_target_network()

        return loss

    def update_target_network(self) -> None:
        """Hard-sync target network parameters from the main Q-network."""

        self.target_network.set_weights(self.q_network.get_weights())
