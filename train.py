"""Train a Deep Q-Network on Gymnasium's CartPole-v1 environment."""

from __future__ import annotations

import csv
import random
from pathlib import Path

import gymnasium as gym
import keras
import numpy as np
import tensorflow as tf

from config import CONFIG
from dqn_agent import DQNAgent
from replay_buffer import ReplayBuffer
from utils import plot_rewards, rolling_average, save_model


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = BASE_DIR / "models"


def set_random_seeds(seed: int) -> None:
    """Seed common random number generators for more repeatable experiments."""

    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    keras.utils.set_random_seed(seed)


def decay_epsilon(epsilon: float) -> float:
    """Exponential epsilon decay with a configured lower bound."""

    return max(CONFIG.epsilon_end, epsilon * CONFIG.epsilon_decay)


def write_training_log(
    path: Path,
    rewards: list[float],
    rolling_rewards: list[float],
    epsilons: list[float],
) -> None:
    """Write episode-level metrics to CSV for reports and plots."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["episode", "reward", "rolling_avg", "epsilon"])
        for episode, (reward, rolling_reward, epsilon) in enumerate(
            zip(rewards, rolling_rewards, epsilons), start=1
        ):
            writer.writerow(
                [
                    episode,
                    f"{reward:.2f}",
                    f"{rolling_reward:.2f}",
                    f"{epsilon:.5f}",
                ]
            )


def main() -> None:
    set_random_seeds(CONFIG.seed)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    env = gym.make("CartPole-v1")
    env.action_space.seed(CONFIG.seed)

    state_size = int(env.observation_space.shape[0])
    action_size = int(env.action_space.n)

    replay_buffer = ReplayBuffer(capacity=CONFIG.buffer_size)
    agent = DQNAgent(
        state_size=state_size,
        action_size=action_size,
        config=CONFIG,
        replay_buffer=replay_buffer,
    )

    rewards: list[float] = []
    rolling_rewards: list[float] = []
    epsilons: list[float] = []
    epsilon = CONFIG.epsilon_start

    print("Training DQN on CartPole-v1")
    print(f"State size: {state_size}, action size: {action_size}")

    for episode in range(1, CONFIG.num_episodes + 1):
        state, _ = env.reset(seed=CONFIG.seed + episode)
        episode_reward = 0.0

        for _step in range(CONFIG.max_steps_per_episode):
            action = agent.act(state, epsilon)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            # Store the transition before learning. Replay memory lets one
            # environment interaction contribute to many future gradient steps.
            replay_buffer.record(state, action, reward, next_state, done)

            agent.learn()

            state = next_state
            episode_reward += reward

            if done:
                break

        rewards.append(episode_reward)
        epsilon = decay_epsilon(epsilon)
        epsilons.append(epsilon)

        current_rolling_average = rolling_average(rewards, CONFIG.rolling_window)[-1]
        rolling_rewards.append(current_rolling_average)

        print(
            f"Episode {episode:03d}/{CONFIG.num_episodes} | "
            f"Reward: {episode_reward:6.1f} | "
            f"Epsilon: {epsilon:.4f} | "
            f"Rolling-{CONFIG.rolling_window}: {current_rolling_average:6.2f}"
        )

    env.close()

    log_path = OUTPUT_DIR / "training_log.csv"
    plot_path = OUTPUT_DIR / "reward_plot.png"
    weights_path = MODEL_DIR / "dqn_cartpole.weights.h5"

    write_training_log(log_path, rewards, rolling_rewards, epsilons)
    plot_rewards(rewards, rolling_rewards, plot_path)
    save_model(agent.q_network, weights_path)

    print("\nTraining complete.")
    print(f"Saved training log to: {log_path}")
    print(f"Saved reward plot to: {plot_path}")
    print(f"Saved model weights to: {weights_path}")


if __name__ == "__main__":
    main()
