"""
dqn_agent.py
Deep Q-Network (DQN) agent.

HOW IT WORKS:
  DQN is a reinforcement learning algorithm that uses a neural network to
  decide which action (skip or invest) will give the highest future reward.

  Key ideas:
  1. QNetwork  - the neural network brain. Given today's market state, it
                 outputs a score (Q-value) for each action. Higher = better.
  2. ReplayBuffer - stores past experiences so the network can learn from
                 them in random batches (avoids learning from correlated data).
  3. Target network - a second, slower-updating copy of the network used to
                 compute stable learning targets (prevents feedback loops).
  4. Epsilon-greedy - during training the agent sometimes picks a random
                 action to explore. epsilon starts at 1.0 (fully random) and
                 decays toward 0.05 (mostly using what it has learned).

Architecture : 3-layer MLP (state_dim -> 128 -> 64 -> action_dim)
Training     : Experience replay + target network (standard DQN)
Exploration  : Epsilon-greedy with multiplicative decay
"""

import numpy as np
import random
from collections import deque

import torch
import torch.nn as nn
import torch.optim as optim


# -----------------------------------------------------------------------
# Neural Network
# -----------------------------------------------------------------------

class QNetwork(nn.Module):
    """
    Maps a market state vector to Q-values for each possible action.

    Input  : state vector (6 features, already normalised)
    Output : Q-value for [skip, invest]  — pick the action with higher Q.
    """

    def __init__(self, state_dim, action_dim, hidden=(128, 64)):
        super().__init__()
        layers = []
        in_dim = state_dim
        for h in hidden:
            # Each hidden layer: linear transform + ReLU activation
            layers += [nn.Linear(in_dim, h), nn.ReLU()]
            in_dim = h
        layers.append(nn.Linear(in_dim, action_dim))  # output layer, no activation
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# -----------------------------------------------------------------------
# Replay Buffer
# -----------------------------------------------------------------------

class ReplayBuffer:
    """
    Stores past (state, action, reward, next_state, done) tuples.

    Why random sampling?
    Consecutive steps are highly correlated — training on them in order
    would make the network overfit to recent patterns. Random mini-batches
    break that correlation and stabilise training.
    """

    def __init__(self, capacity=50_000):
        # deque with maxlen automatically drops the oldest entry when full
        self.buf = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        """Add one experience tuple."""
        self.buf.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        """Return a random mini-batch as separate numpy arrays."""
        batch = random.sample(self.buf, batch_size)
        s, a, r, ns, d = zip(*batch)
        return (
            np.array(s,  dtype=np.float32),
            np.array(a,  dtype=np.int64),
            np.array(r,  dtype=np.float32),
            np.array(ns, dtype=np.float32),
            np.array(d,  dtype=np.float32),
        )

    def __len__(self):
        return len(self.buf)


# -----------------------------------------------------------------------
# DQN Agent
# -----------------------------------------------------------------------

class DQNAgent:
    """
    Combines QNetwork + ReplayBuffer into a trainable agent.

    Parameters
    ----------
    state_dim      : int   - length of state vector (6 in this project)
    action_dim     : int   - number of discrete actions (2: skip / invest)
    lr             : float - Adam learning rate (how fast weights update)
    gamma          : float - discount factor. 0.99 means future rewards
                             are almost as valuable as immediate ones.
    eps_start      : float - starting exploration rate (1.0 = fully random)
    eps_end        : float - minimum exploration rate (always 5% random)
    eps_decay      : float - multiply eps by this each step (0.995 = slow decay)
    batch_size     : int   - experiences sampled per gradient update
    target_update  : int   - copy online weights to target every N steps
    buffer_capacity: int   - max experiences stored
    """

    def __init__(
        self,
        state_dim,
        action_dim,
        lr=1e-3,
        gamma=0.99,
        eps_start=1.0,
        eps_end=0.05,
        eps_decay=0.995,
        batch_size=64,
        target_update=100,
        buffer_capacity=50_000,
    ):
        self.action_dim    = action_dim
        self.gamma         = gamma
        self.eps           = eps_start      # current exploration rate
        self.eps_end       = eps_end
        self.eps_decay     = eps_decay
        self.batch_size    = batch_size
        self.target_update = target_update
        self.steps_done    = 0              # total gradient steps taken

        # Use GPU if available, otherwise CPU
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Online network: updated every step
        self.online = QNetwork(state_dim, action_dim).to(self.device)
        # Target network: updated every `target_update` steps — provides stable targets
        self.target = QNetwork(state_dim, action_dim).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()  # target never trains directly

        self.optimizer = optim.Adam(self.online.parameters(), lr=lr)
        self.buffer    = ReplayBuffer(buffer_capacity)
        self.loss_fn   = nn.MSELoss()

    # ------------------------------------------------------------------
    # Action selection
    # ------------------------------------------------------------------

    def select_action(self, state, greedy=False):
        """
        Choose skip (0) or invest (1).

        During training (greedy=False): epsilon-greedy — random with
        probability eps, otherwise pick the action with highest Q-value.
        During evaluation (greedy=True): always pick the best Q-value.
        """
        if not greedy and random.random() < self.eps:
            return random.randrange(self.action_dim)  # explore

        # Exploit: ask the network which action looks best
        state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q = self.online(state_t)
        return int(q.argmax(dim=1).item())

    # ------------------------------------------------------------------
    # Learning step
    # ------------------------------------------------------------------

    def learn(self):
        """
        Sample a mini-batch from the replay buffer and do one gradient update.

        The Bellman equation tells us what Q-value we should have predicted:
            Q_target = reward + gamma * max(Q_next)   (if not done)
            Q_target = reward                          (if episode ended)

        We minimise MSE between our current prediction and this target.
        """
        if len(self.buffer) < self.batch_size:
            return None  # wait until buffer has enough experiences

        s, a, r, ns, d = self.buffer.sample(self.batch_size)

        # Move everything to the right device (CPU or GPU)
        s  = torch.FloatTensor(s).to(self.device)
        a  = torch.LongTensor(a).unsqueeze(1).to(self.device)
        r  = torch.FloatTensor(r).unsqueeze(1).to(self.device)
        ns = torch.FloatTensor(ns).to(self.device)
        d  = torch.FloatTensor(d).unsqueeze(1).to(self.device)

        # What did the online network predict for the actions actually taken?
        q_curr = self.online(s).gather(1, a)

        # What does the target network say the best next Q is?
        with torch.no_grad():
            q_next   = self.target(ns).max(dim=1, keepdim=True)[0]
            q_target = r + self.gamma * q_next * (1 - d)  # zero out if done

        loss = self.loss_fn(q_curr, q_target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # Slowly reduce exploration so the agent relies more on what it learned
        self.eps = max(self.eps_end, self.eps * self.eps_decay)
        self.steps_done += 1

        # Periodically sync target network to online network
        if self.steps_done % self.target_update == 0:
            self.target.load_state_dict(self.online.state_dict())

        return loss.item()

    def push(self, *args):
        """Shortcut so train.py can call agent.push() instead of agent.buffer.push()."""
        self.buffer.push(*args)

    def save(self, path):
        """Save the trained network weights to a file."""
        torch.save(self.online.state_dict(), path)

    def load(self, path):
        """Load previously saved weights (for evaluation or continued training)."""
        self.online.load_state_dict(torch.load(path, map_location=self.device))
        self.target.load_state_dict(self.online.state_dict())

# =============================================================================
# FILE SUMMARY
# =============================================================================
# This file implements the Deep Q-Network (DQN) algorithm used by every
# training and comparison script in the project.
#
# Three classes:
#   QNetwork     -- a 3-layer neural network that maps a market state to
#                   Q-values (expected future reward) for each action.
#   ReplayBuffer -- stores past (state, action, reward, next_state, done)
#                   tuples and returns random mini-batches for training.
#   DQNAgent     -- combines the network and buffer; handles action selection
#                   (epsilon-greedy), learning (Bellman update), and saving/
#                   loading model weights.
#
# Used by : train.py, train_marl.py, baselines.py, ablation_lambda.py,
#           ablation_beta.py, compare_oil.py, compare_single_vs_marl.py,
#           compare_rf_dqn.py
# =============================================================================