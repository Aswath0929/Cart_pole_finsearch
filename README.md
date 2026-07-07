# DQN CartPole Project

This folder contains a complete Deep Q-Network (DQN) implementation for the classic inverted pendulum control problem using `CartPole-v1` from Gymnasium.

In CartPole, a cart moves left or right on a track while a pole is hinged to the cart. The state has four continuous values:

- cart position
- cart velocity
- pole angle
- pole angular velocity

The action space has two discrete actions:

- push the cart left
- push the cart right

The goal is to keep the pole balanced for as long as possible. In `CartPole-v1`, the maximum episode reward is 500.

## How DQN Works

DQN combines Q-learning with a neural network. Instead of storing a table of Q-values for every state-action pair, the neural network approximates the function `Q(state, action)`. For CartPole, the network receives the 4-value state vector and outputs two Q-values, one for each action.

The implementation uses three important stabilization ideas:

- Experience replay: transitions are stored in a replay buffer and sampled randomly. This reduces correlation between consecutive environment steps and makes training more stable.
- Target network: a separate network computes the Bellman target. It is periodically copied from the main Q-network so the target does not change on every gradient update.
- Epsilon-greedy exploration: early in training, the agent often chooses random actions. As epsilon decays, it increasingly chooses the action with the highest predicted Q-value.

The Bellman target used for training is:

```text
target = reward + gamma * max_a' Q_target(next_state, a') * (1 - done)
```

If an episode has ended, `done` is true, so the future-value term becomes zero.

## Folder Structure

```text
dqn_cartpole/
├── README.md
├── requirements.txt
├── config.py
├── replay_buffer.py
├── dqn_agent.py
├── train.py
├── utils.py
├── models/
│   └── .gitkeep
└── outputs/
    └── .gitkeep
```

File roles:

- `config.py`: central hyperparameters such as discount factor, epsilon schedule, learning rate, batch size, replay buffer size, target update frequency, and training length.
- `replay_buffer.py`: fixed-capacity replay memory with random minibatch sampling.
- `dqn_agent.py`: DQN agent, Q-network, target network, epsilon-greedy action selection, Bellman target calculation, and learning step.
- `train.py`: full training loop, console logging, CSV logging, reward plotting, and model weight saving.
- `utils.py`: helper functions for rolling averages, plotting, and model save/load.
- `models/`: stores trained model weights.
- `outputs/`: stores training logs and reward plots.

## Setup

From this folder:

```bash
pip install -r requirements.txt
```

If you are using a virtual environment, activate it before installing dependencies.

## Run Training

From this folder:

```bash
python train.py
```

Training prints the episode reward, epsilon, and rolling average reward over the last 40 episodes. When training finishes, it writes:

- `outputs/training_log.csv`
- `outputs/reward_plot.png`
- `models/dqn_cartpole.weights.h5`

## Notes for Reports

The code includes detailed comments explaining the Q-network, target network, replay buffer, epsilon-greedy policy, and Bellman update. These comments are intended to support a written explanation of how DQN works for the inverted pendulum problem.
