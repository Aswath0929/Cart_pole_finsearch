"""Utility helpers for training, plotting, and model persistence."""

from pathlib import Path
from typing import Sequence

import keras
import matplotlib.pyplot as plt
import numpy as np


def rolling_average(values: Sequence[float], window: int) -> list[float]:
    """Compute the trailing rolling average used to summarize learning."""

    if window <= 0:
        raise ValueError("rolling average window must be positive.")

    averages: list[float] = []
    for index in range(len(values)):
        start = max(0, index - window + 1)
        averages.append(float(np.mean(values[start : index + 1])))
    return averages


def plot_rewards(
    rewards: Sequence[float],
    rolling_rewards: Sequence[float],
    output_path: str | Path,
) -> None:
    """Save a plot of raw episodic reward and rolling average reward."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    episodes = np.arange(1, len(rewards) + 1)

    plt.figure(figsize=(10, 6))
    plt.plot(episodes, rewards, label="Episode reward", alpha=0.55)
    plt.plot(episodes, rolling_rewards, label="Rolling average", linewidth=2.2)
    plt.axhline(y=475, color="tab:green", linestyle="--", linewidth=1.5, label="Solved level")
    plt.title("DQN Training on CartPole-v1")
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def save_model(model: keras.Model, path: str | Path) -> None:
    """Save Keras model weights, creating the destination folder if needed."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save_weights(path)


def load_model(model: keras.Model, path: str | Path) -> keras.Model:
    """Load saved weights into an already constructed compatible model."""

    model.load_weights(path)
    return model
