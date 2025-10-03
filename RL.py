import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import random
from collections import deque
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import StandardScaler

# -----------------------------------------------
# Environment for S&P500 Trading
# -----------------------------------------------
class TradingEnvironment:
    def __init__(self, df, initial_balance=100000, window_size=10):
        self.df = df.reset_index(drop=True)
        self.initial_balance = initial_balance
        self.window_size = window_size
        self.reset()

    def reset(self):
        self.balance = self.initial_balance
        self.shares_held = 0
        self.current_step = self.window_size
        self.net_worth = self.initial_balance
        self.max_net_worth = self.initial_balance
        self.trades = []
        return self._get_state()

    def _get_state(self):
        window = self.df.iloc[self.current_step-self.window_size:self.current_step].copy()
        state = []
        # Returns
        returns = window['Close'].pct_change().fillna(0).values
        state.extend(returns)
        # Volatility (std of returns)
        vol = np.std(returns)
        state.extend([vol]*self.window_size)
        # Momentum (price difference)
        mom = np.diff(window['Close'], prepend=window['Close'].iloc[0])
        state.extend(mom)
        # Z-score normalized indicators
        scaler = StandardScaler()
        scaled = scaler.fit_transform(window[['Close','Volume']])
        state.extend(scaled.flatten())
        return np.array(state, dtype=np.float32)

    def step(self, action):
        """
        Action: 0 = hold, 1 = buy, 2 = sell
        """
        current_price = self.df['Close'].iloc[self.current_step]
        reward = 0
        if action == 1:  # Buy
            if self.balance > 0:
                shares_to_buy = self.balance // current_price
                self.balance -= shares_to_buy * current_price
                self.shares_held += shares_to_buy
                self.trades.append(('buy', shares_to_buy, current_price))
        elif action == 2:  # Sell
            if self.shares_held > 0:
                self.balance += self.shares_held * current_price
                self.trades.append(('sell', self.shares_held, current_price))
                self.shares_held = 0
        # Update net worth
        self.net_worth = self.balance + self.shares_held * current_price
        self.max_net_worth = max(self.max_net_worth, self.net_worth)
        # Reward = change in net worth
        reward = self.net_worth - self.initial_balance
        done = self.current_step >= len(self.df)-1
        self.current_step += 1
        next_state = self._get_state()
        return next_state, reward, done

# -----------------------------------------------
# Replay Memory
# -----------------------------------------------
class ReplayMemory:
    def __init__(self, capacity):
        self.memory = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)

# -----------------------------------------------
# DQN Network
# -----------------------------------------------
class DQN(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(DQN, self).__init__()
        self.fc1 = nn.Linear(input_dim, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, output_dim)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)

# -----------------------------------------------
# Agent
# -----------------------------------------------
class DQNAgent:
    def __init__(self, state_size, action_size, lr=1e-3, gamma=0.99, epsilon=1.0, epsilon_min=0.01, epsilon_decay=0.995):
        self.state_size = state_size
        self.action_size = action_size
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        self.memory = ReplayMemory(10000)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.policy_net = DQN(state_size, action_size).to(self.device)
        self.target_net = DQN(state_size, action_size).to(self.device)
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.update_target()

    def update_target(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())

    def act(self, state):
        if np.random.rand() < self.epsilon:
            return random.randrange(self.action_size)
        state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q_values = self.policy_net(state)
        return q_values.argmax().item()

    def remember(self, state, action, reward, next_state, done):
        self.memory.push(state, action, reward, next_state, done)

    def replay(self, batch_size):
        if len(self.memory) < batch_size:
            return
        minibatch = self.memory.sample(batch_size)
        states = torch.FloatTensor([m[0] for m in minibatch]).to(self.device)
        actions = torch.LongTensor([m[1] for m in minibatch]).unsqueeze(1).to(self.device)
        rewards = torch.FloatTensor([m[2] for m in minibatch]).to(self.device)
        next_states = torch.FloatTensor([m[3] for m in minibatch]).to(self.device)
        dones = torch.FloatTensor([float(m[4]) for m in minibatch]).to(self.device)

        current_q = self.policy_net(states).gather(1, actions)
        next_q = self.target_net(next_states).max(1)[0].detach()
        expected_q = rewards + self.gamma * next_q * (1 - dones)
        expected_q = expected_q.unsqueeze(1)
        loss = nn.MSELoss()(current_q, expected_q)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

# -----------------------------------------------
# Helper functions
# -----------------------------------------------
def compute_sharpe_ratio(returns, risk_free_rate=0):
    returns = np.array(returns)
    excess_ret = returns - risk_free_rate/252
    return np.mean(excess_ret)/ (np.std(excess_ret) + 1e-8) * np.sqrt(252)

def compute_max_drawdown(values):
    values = np.array(values)
    peak = values[0]
    drawdowns = []
    for v in values:
        peak = max(peak, v)
        drawdowns.append((peak - v)/peak)
    return max(drawdowns)

# -----------------------------------------------
# Main Training Loop
# -----------------------------------------------
if __name__ == "__main__":
    # Load data
    df = pd.read_csv("SP500.csv", parse_dates=['Date'])
    df.sort_values('Date', inplace=True)

    env = TradingEnvironment(df)
    state_size = env._get_state().shape[0]
    action_size = 3
    agent = DQNAgent(state_size, action_size)

    episodes = 100
    batch_size = 32

    all_rewards = []
    all_net_worths = []

    for e in range(episodes):
        state = env.reset()
        done = False
        total_reward = 0
        while not done:
            action = agent.act(state)
            next_state, reward, done = env.step(action)
            agent.remember(state, action, reward, next_state, done)
            agent.replay(batch_size)
            state = next_state
            total_reward += reward
        all_rewards.append(total_reward)
        all_net_worths.append(env.net_worth)
        agent.update_target()
        print(f"Episode {e+1}/{episodes}, Net Worth: {env.net_worth:.2f}, Reward: {total_reward:.2f}, Epsilon: {agent.epsilon:.2f}")

    # Metrics
    daily_returns = np.diff(all_net_worths)/all_net_worths[:-1]
    sharpe = compute_sharpe_ratio(daily_returns)
    max_dd = compute_max_drawdown(all_net_worths)
    cumulative_return = (all_net_worths[-1]-all_net_worths[0])/all_net_worths[0]

    print(f"Sharpe Ratio: {sharpe:.2f}")
    print(f"Maximum Drawdown: {max_dd*100:.2f}%")
    print(f"Cumulative Return: {cumulative_return*100:.2f}%")

    # Plots
    plt.figure(figsize=(12,6))
    plt.plot(df['Date'].iloc[env.window_size:], all_net_worths, label="Net Worth")
    plt.title("DQN Agent Net Worth Over Time")
    plt.xlabel("Date")
    plt.ylabel("Net Worth")
    plt.legend()
    plt.show()
