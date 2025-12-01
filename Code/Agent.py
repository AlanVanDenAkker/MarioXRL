import torch
import numpy as np
from DQN import *

from tensordict import TensorDict, nn
from torchrl.data import TensorDictReplayBuffer, LazyMemmapStorage
from torch.nn.utils import clip_grad_norm_
from gym_super_mario_bros.actions import COMPLEX_MOVEMENT, RIGHT_ONLY



class Agent:
    def __init__(self, input_dims, num_actions, len_Z):
        self.num_actions = num_actions
        self.learn_step_counter = 0

        self.lr0 = 0.00025
        self.H = 800_000
        self.gamma = 0.99
        self.epsilon = 1
        self.eps_min = 0.05
        self.decay = 0.99999975
        self.batch_size = 32
        self.sync_network_rate = 10_000
        self.device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

        # Load the actor network
        self.online_actor = DiversityActor(input_dims, num_actions, len_Z)
        self.online_actor.load_pretrained_encoder('./Networks/mario_encoder.pth')
        self.target_actor = DiversityActor(input_dims, num_actions, len_Z, freeze=True)
        self.target_actor.load_state_dict(self.online_actor.state_dict())

        # load the discriminator network
        self.online_discriminator = DiversityDiscriminator(input_dims, len_Z)
        self.online_discriminator.load_pretrained_encoder('./Networks/mario_encoder.pth')
        self.target_discriminator = DiversityActor(input_dims, num_actions, len_Z, freeze=True)
        self.target_discriminator.load_state_dict(self.online_actor.state_dict())

        self.optimizer_actor = torch.optim.Adam([
            {"params": self.online_actor.conv_parameters(), "lr": self.lr0 * 0.1},
            {"params": self.online_actor.nonconv_parameters(), "lr": self.lr0},
        ])

        self.optimizer_discriminator = torch.optim.Adam([
            {"params": self.online_discriminator.conv_parameters(), "lr": self.lr0 * 0.1},
            {"params": self.online_discriminator.nonconv_parameters(), "lr": self.lr0},
        ])

        self.scheduler_actor = torch.optim.lr_scheduler.LambdaLR(self.optimizer_actor, lr_lambda=lambda t: max(1e-5 / self.lr0,
                                                                                                         0.5 ** (t / self.H)))

        self.scheduler_discriminator = torch.optim.lr_scheduler.LambdaLR(self.optimizer_discriminator, lr_lambda=lambda t: max(1e-5 / self.lr0,
                                                                                                         0.5 ** (t / self.H)))

        self.loss_fn = torch.nn.SmoothL1Loss()

        replay_buffer_capacity = 500_000
        storage = LazyMemmapStorage(replay_buffer_capacity)
        self.replay_buffer = TensorDictReplayBuffer(storage=storage)


    def choose_action(self, observation, z):
        if np.random.random() < self.epsilon:
            return np.random.randint(0, self.num_actions)
        else:
            observation = torch.tensor(np.array(observation), dtype=torch.float32).unsqueeze(0)\
                .to(self.online_actor.device)
            return torch.argmax(self.online_actor(observation, z)).item()

    def get_state_importance(self, observation):
        observation = torch.tensor(np.array(observation), dtype=torch.float32).unsqueeze(0) \
            .to(self.online_actor.device)
        q_values = self.online_actor(observation)
        best_action = torch.max(q_values).item()
        worst_action = torch.min(q_values).item()
        importance = best_action - worst_action
        full_q_values = q_values.squeeze(0).detach().cpu().numpy()
        return best_action, worst_action, importance, full_q_values

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon * self.decay, self.eps_min)

    def store_in_memory(self, state, action, reward, next_state, done):
        state_tensor = torch.tensor(np.array(state), dtype=torch.uint8)
        next_state_tensor = torch.tensor(np.array(next_state), dtype=torch.uint8)

        self.replay_buffer.add(TensorDict({
            "state": state_tensor,
            "action": torch.tensor(action),
            "reward": torch.tensor(reward, dtype=torch.float32),
            "next_state": next_state_tensor,
            "done": torch.tensor(done)
        }, batch_size=[]))

    def sync_networks(self):
        if self.learn_step_counter % self.sync_network_rate == 0 and self.learn_step_counter > 0:
            self.target_network.load_state_dict(self.online_network.state_dict())

    def save_model(self, path):
        torch.save(self.online_network.state_dict(), path)

    def load_model(self, path):
        self.online_network.load_state_dict(torch.load(path, map_location=self.device))
        self.target_network.load_state_dict(torch.load(path, map_location=self.device))

    def parameter_std(self):
        return torch.cat([p.data.flatten() for p in self.online_network.parameters()]).std().item()

    def optimize_model(self):
        if len(self.replay_buffer) < self.batch_size:
            return

        self.sync_networks()

        self.optimizer.zero_grad()

        samples = self.replay_buffer.sample(self.batch_size).to(self.online_network.device)

        keys = ('state', 'action', 'reward', 'next_state', 'done')

        states, actions, rewards, next_states, dones = [samples[key] for key in keys]

        states = states.to(torch.float32)
        next_states = next_states.to(torch.float32)

        q_values = self.online_network(states)
        q_values = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            online_next_q = self.online_network(next_states)
            target_next_q = self.target_network(next_states)

        best_actions = online_next_q.argmax(dim=1)

        next_q = target_next_q.gather(
            1, best_actions.unsqueeze(1)
        ).squeeze(1)


        target_q = rewards + self.gamma * next_q * (1 - dones.float())

        loss = self.loss_fn(q_values, target_q)
        loss.backward()
        clip_grad_norm_(self.online_network.parameters(), max_norm=1.0)

        self.optimizer.step()
        self.scheduler.step()
        self.learn_step_counter += 1

        self.decay_epsilon()
