import gymnasium as gym
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import random
import numpy as np
from collections import deque
import time
import copy
from scipy.stats import t
from numpy import trapz
from gymnasium.wrappers import TimeLimit


class DQN(nn.Module):
    def __init__(self, n_inputs=50):
        super(DQN, self).__init__()
        self.fc1 = nn.Linear(n_inputs, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, 3)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


class ReplayMemory(object):
    """
    This class represents the replay memory of the agent.
    """

    def __init__(self, capacity):
        self.memory = deque([], maxlen=capacity)

    def push(self, state_action_pair):
        self.memory.append(state_action_pair)

    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)


class Optimizer:
    def __init__(self, replay_memory, online_net, target_net, batch_size):
        self.replay_memory = replay_memory
        self.online_net = online_net
        self.target_net = target_net
        self.batch_size = batch_size
        self.optimizer = optim.Adam(online_net.parameters(), lr=3e-4, weight_decay=0)

    def optimize(self):
        if len(self.replay_memory) < self.batch_size:
            # Aiaiai, no optimisation
            return

        # A single transition is in the form of: (state, action, next_state, reward, done)
        transitions = self.replay_memory.sample(self.batch_size)

        # A single transition is in the form of: (state, action, next_state, reward, done)
        batch_state, batch_action, batch_next_state, batch_reward, batch_done = zip(*transitions)
        batch_state = torch.stack(batch_state).float()
        batch_action = torch.tensor(batch_action, dtype=torch.long)
        batch_reward = torch.tensor(batch_reward, dtype=torch.float32)
        batch_next_state = torch.stack(batch_next_state).float()
        batch_done = torch.tensor(batch_done, dtype=torch.bool)

        # Compute q-values for current state and action taken
        q_values = self.online_net.forward(batch_state)
        q_values = q_values.gather(1, batch_action.unsqueeze(1))

        with torch.no_grad():
            online_next_q = self.online_net(batch_next_state)
            target_next_q = self.target_net(batch_next_state)

        best_actions = online_next_q.argmax(dim=1)

        next_q = target_next_q.gather(
            1, best_actions.unsqueeze(1)
        ).squeeze(1)

        # Compute the target q values by complaining to the RHS of the Bellman-equation
        target_q_values = batch_reward + (0.99 * next_q)

        # If the next state is a done state, the target q-value is soley the reward
        target_q_values[batch_done] = batch_reward[batch_done]

        # Compute the loss and optimize for this.
        loss = F.smooth_l1_loss(q_values, target_q_values.unsqueeze(1))
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online_net.parameters(), max_norm=1.0)
        self.optimizer.step()

        i = 0


def test_net(online_net, rbf, max_episodes=100, max_time_sec=5.0):
    online_net.eval()
    env = gym.make("MountainCar-v0")
    env = TimeLimit(env, max_episode_steps=200)

    start_time = time.monotonic()
    episode_returns = []
    episodes = 0

    with torch.no_grad():
        while episodes < max_episodes and (time.monotonic() - start_time) < max_time_sec:
            state, _ = env.reset()
            state = rbf.transform(state)

            done = False
            episode_return = 0.0

            while not done and (time.monotonic() - start_time) < max_time_sec:
                action = online_net(state).argmax().item()
                state, reward, terminated, truncated, _ = env.step(action)

                done = terminated or truncated
                state = torch.tensor(state, dtype=torch.float32)
                state = rbf.transform(state)

                episode_return += reward

            episode_returns.append(episode_return)
            episodes += 1

    env.close()
    online_net.train()

    mean = np.mean(episode_returns)
    std = np.std(episode_returns)

    if len(episode_returns) > 1:
        std_err = std / np.sqrt(len(episode_returns))
        t_value = t.ppf(0.975, len(episode_returns) - 1)
        ci_lower = mean - t_value * std_err
        ci_upper = mean + t_value * std_err
    else:
        ci_lower = mean
        ci_upper = mean

    return {
        "mean": mean,
        "std": std,
        "95% CI": (ci_lower, ci_upper)
    }


def polyak_update(model_target, model):
    for param_target, param in zip(model_target.parameters(), model.parameters()):
        param_target.data.copy_((1 - 0.01) * param_target.data + 0.01 * param.data)


class RBFFeatures:
    def __init__(self, n_centers=50, gamma=10.0):
        self.n_centers = n_centers
        self.gamma = gamma

        self.pos_min = -1.2
        self.pos_max = 0.6
        self.vel_min = -0.07
        self.vel_max = 0.07

        self.centers = self._create_centers()

    def _create_centers(self):
        grid_size_pos = int(np.sqrt(self.n_centers))
        grid_size_vel = int(np.ceil(self.n_centers / grid_size_pos))

        pos_vals = np.linspace(0.0, 1.0, grid_size_pos)
        vel_vals = np.linspace(0.0, 1.0, grid_size_vel)

        centers = []
        for p in pos_vals:
            for v in vel_vals:
                centers.append([p, v])

        centers = centers[:self.n_centers]
        return torch.tensor(centers, dtype=torch.float32)

    def normalize_state(self, state):
        position = state[0]
        velocity = state[1]

        position = (position - self.pos_min) / (self.pos_max - self.pos_min)
        velocity = (velocity - self.vel_min) / (self.vel_max - self.vel_min)

        return torch.tensor([position, velocity], dtype=torch.float32)

    def transform(self, state):
        if not isinstance(state, torch.Tensor):
            state = torch.tensor(state, dtype=torch.float32)

        state = self.normalize_state(state)

        diff = self.centers - state.unsqueeze(0)
        dist_sq = torch.sum(diff ** 2, dim=1)

        features = torch.exp(-self.gamma * dist_sq)
        return features


def run_no_feedback():
    # print('running no_feedback')
    env = gym.make("MountainCar-v0")
    env = TimeLimit(env, max_episode_steps=200)

    online_net = DQN()
    target_net = DQN()
    target_net.load_state_dict(online_net.state_dict())
    replay_memory = ReplayMemory(2_000)
    optimizer = Optimizer(replay_memory, online_net, target_net, 16)
    rbf = RBFFeatures(n_centers=50, gamma=10.0)

    epsilon = 1.0
    nr_steps = 150_000
    step = -1

    test_means = []
    test_LB = []
    test_UB = []
    test_std = []
    best_score = -9999
    best_state_dict = None

    env_solved = False
    env_solved_step = None

    while step < nr_steps:
        SEED = random.randint(0, 10000)
        state = env.reset(seed=SEED)
        state = rbf.transform(state[0])

        done = False

        while not done:
            if random.random() < epsilon:
                action = env.action_space.sample()
            else:
                action = online_net(state).argmax().item()

            next_state, reward, terminated, truncated, info = env.step(action)

            done = terminated or truncated
            next_state = rbf.transform(next_state)

            replay_memory.push((state, action, next_state, reward, done))
            state = next_state
            # env.render()

            step += 1
            if step > 2000:
                epsilon = max(0.05, epsilon * 0.99997)
                optimizer.optimize()
                polyak_update(target_net, online_net)

            if step % 5_000 == 0:
                test_result = test_net(online_net, rbf)
                avg_reward = test_result["mean"]
                test_std.append(float(test_result["std"]))
                ci_lower, ci_upper = test_result["95% CI"]
                test_means.append(float(avg_reward))
                test_LB.append(float(ci_lower))
                test_UB.append(float(ci_upper))
                online_net.train()
                # print(
                #     f'step: {step}, epsilon: {epsilon:.2f}, avg reward: {avg_reward:.2f} (95% CI: {ci_lower:.2f} - {ci_upper:.2f})')

                if avg_reward > -110 and not env_solved:
                    # print('Environment solved in {:d} steps.'.format(step))
                    env_solved = True
                    env_solved_step = step

                if ci_lower > best_score:
                    best_score = ci_lower
                    best_state_dict = copy.deepcopy(online_net.state_dict())
                    # print('New best score:')
                    # print(ci_lower, avg_reward, ci_upper)

    # online_net.load_state_dict(best_state_dict)
    # torch.save(online_net.state_dict(), 'online_net_mountaincar.pth')

    auc = trapz(test_means)

    return (test_means, test_std, test_LB, test_UB, env_solved_step, auc)

    env.close()
    env = gym.make("MountainCar-v0", render_mode='human')
    env = TimeLimit(env, max_episode_steps=200)

    while True:
        state, _ = env.reset()
        state = rbf.transform(state)
        done = False

        while not done:
            action = online_net(state).argmax().item()

            state, reward, done, truncated, info = env.step(action)
            done = done or truncated
            state = rbf.transform(state)
            env.render()
#

if __name__ == '__main__':
    run_no_feedback()