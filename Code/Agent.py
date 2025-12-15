import torch
import numpy as np
from DQN import *
from HelperFunctions import *

from tensordict import TensorDict, nn
from torchrl.data import TensorDictReplayBuffer, LazyMemmapStorage
from torch.nn.utils import clip_grad_norm_
from gym_super_mario_bros.actions import COMPLEX_MOVEMENT, RIGHT_ONLY



class Agent:
    def __init__(self, input_dims, num_actions, len_Z, rm):
        self.num_actions = num_actions
        self.learn_step_counter = 0

        self.lr0 = 6e-5
        self.H = 1_500_000
        self.gamma = 0.99
        self.epsilon = 1.0
        self.eps_min = 0.1
        self.decay = 0.9999997
        self.batch_size = 32
        self.sync_network_rate = 10_000
        self.device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

        # Load the actor network
        self.online_network = DiversityActor(input_dims, num_actions, len_Z)
        self.online_network.load_pretrained_encoder('./Networks/mario_encoder.pth')
        self.target_network = DiversityActor(input_dims, num_actions, len_Z, freeze=True)
        self.target_network.load_state_dict(self.online_network.state_dict())

        self.optimizer = torch.optim.Adam([
            {"params": self.online_network.conv_parameters(),
             "lr": self.lr0 * 0.3,
             "weight_decay": 1e-6},

            {"params": self.online_network.nonconv_parameters(),
             "lr": self.lr0,
             "weight_decay": 1e-6},
        ])

        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=lambda t: max(1e-5 / self.lr0,
                                                                                                         0.5 ** (t / self.H)))
        self.loss_fn = torch.nn.SmoothL1Loss()

        # Make a connection to the RM class
        self.replay_buffer = rm


    def choose_action(self, observation, z):
        if np.random.random() < self.epsilon:
            return np.random.randint(0, self.num_actions)
        else:
            self.online_network.eval()
            observation = torch.tensor(np.array(observation), dtype=torch.float32).unsqueeze(0)\
                .to(self.online_network.device)
            return torch.argmax(self.online_network(observation, z)).item()

    def get_state_importance(self, observation):
        observation = torch.tensor(np.array(observation), dtype=torch.float32).unsqueeze(0) \
            .to(self.online_network.device)
        q_values = self.online_network(observation)
        best_action = torch.max(q_values).item()
        worst_action = torch.min(q_values).item()
        importance = best_action - worst_action
        full_q_values = q_values.squeeze(0).detach().cpu().numpy()
        return best_action, worst_action, importance, full_q_values

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon * self.decay, self.eps_min)

    def sync_networks(self):
        if self.learn_step_counter % self.sync_network_rate == 0 and self.learn_step_counter > 0:
            self.target_network.load_state_dict(self.online_network.state_dict())

    def save_model(self, path):
        checkpoint = {
            "online_state_dict": self.online_network.state_dict(),
            "target_state_dict": self.target_network.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "epsilon": self.epsilon,
            "learn_step_counter": self.learn_step_counter,
        }
        torch.save(checkpoint, path)

    def load_model(self, path):
        checkpoint = torch.load(path, map_location=self.device)

        if isinstance(checkpoint, dict) and "online_state_dict" in checkpoint:
            self.online_network.load_state_dict(checkpoint["online_state_dict"])
            self.target_network.load_state_dict(checkpoint["target_state_dict"])
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            self.epsilon = checkpoint.get("epsilon", self.epsilon)
            self.learn_step_counter = checkpoint.get("learn_step_counter", self.learn_step_counter)
        else:
            # Backwards compatibility with checkpoints that only stored network weights.
            self.online_network.load_state_dict(checkpoint)
            self.target_network.load_state_dict(checkpoint)

    def parameter_std(self):
        return torch.cat([p.data.flatten() for p in self.online_network.parameters()]).std().item()

    def optimize_model(self, mask_d, mask_r):
        self.online_network.train()
        if len(self.replay_buffer) < self.batch_size:
            return

        self.sync_networks()

        self.optimizer.zero_grad()

        samples = self.replay_buffer.sample(self.batch_size).to(self.online_network.device)

        # state, action, r_ext, r_int, z_idx, next_state, died
        keys = ('state', 'action', 'reward_ext', 'reward_int', 'z', 'next_state', 'done')

        states, actions, r_ext, r_int, z_idx, next_states, dones = [samples[key] for key in keys]
        states = random_shift(states, pad=5); next_states = random_shift(next_states, pad=5) # to prevent overfitting

        # Re one-hot encode the z
        z = torch.nn.functional.one_hot(z_idx.long(), num_classes=3).float()

        # Reward computation
        d = mask_d[z_idx.long()]  # shape [B], 0/1
        r = mask_r[z_idx.long()]  # shape [B], 0/1

        only_in = (d == 0) * 1
        only_ex = (d == 1) * (r == 0) * 1
        both = (d == 1) * (r == 1) * 1

        r_total = only_in * r_int + only_ex * r_ext + both * (r_ext + (r_int + 3))

        states = states.to(torch.float32)
        next_states = next_states.to(torch.float32)

        q_values = self.online_network(states, z)
        q_values = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            online_next_q = self.online_network(next_states, z)
            target_next_q = self.target_network(next_states, z)

        best_actions = online_next_q.argmax(dim=1)

        next_q = target_next_q.gather(
            1, best_actions.unsqueeze(1)
        ).squeeze(1)


        target_q = r_total + self.gamma * next_q * (1 - dones.float())

        loss = self.loss_fn(q_values, target_q)
        loss.backward()
        clip_grad_norm_(self.online_network.parameters(), max_norm=1.0)

        self.optimizer.step()
        self.scheduler.step()
        self.learn_step_counter += 1

        self.decay_epsilon()
