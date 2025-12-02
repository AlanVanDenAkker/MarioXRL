import torch
import numpy as np
import math
from DQN import *

from tensordict import TensorDict, nn
from torchrl.data import TensorDictReplayBuffer, LazyMemmapStorage
from torch.nn.utils import clip_grad_norm_
from gym_super_mario_bros.actions import COMPLEX_MOVEMENT, RIGHT_ONLY



class Discriminator:
    def __init__(self, input_dims, len_Z, rm):
        self.learn_step_counter = 0

        self.lr0 = 3e-4
        self.batch_size = 32
        self.sync_network_rate = 10_000
        self.device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

        # load the discriminator network
        self.online_network = DiversityDiscriminator(input_dims, len_Z)
        self.online_network.load_pretrained_encoder('./Networks/mario_encoder.pth')

        self.optimizer = torch.optim.Adam([
            {"params": self.online_network.conv_parameters(), "lr": self.lr0 * 0.1},
            {"params": self.online_network.nonconv_parameters(), "lr": self.lr0},
        ])


        self.loss_fn = torch.nn.CrossEntropyLoss()

        self.replay_buffer = rm


    def intrinsic_reward(self, observation, z_idx):

        # Recompute observation
        observation = torch.tensor(np.array(observation), dtype=torch.float32).unsqueeze(0).to(self.online_network.device)

        # Compute probabilities over z
        pred_z = self.online_network.forward(observation).clamp(min=1e-8)
        pred_z = torch.softmax(pred_z, dim=1)

        # What odds did I assign z?
        q_z = pred_z[0, z_idx]

        # Compute actual reward
        vals = []
        for i in range(pred_z.size(1)):
            if i == z_idx:
                continue
            ratio = q_z / (q_z + pred_z[0, i] + 1e-8)
            vals.append(torch.log(ratio + 1e-8))

        r_int = torch.min(torch.stack(vals)).item()

        # Make sure the reward is never nan or -inf
        if not math.isfinite(r_int):
            r_int = -3.0
        r_int = max(min(r_int, 0.0), -3.0)

        return r_int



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

    def save_model(self, path):
        torch.save(self.online_network.state_dict(), path)

    def load_model(self, path):
        self.online_network.load_state_dict(torch.load(path, map_location=self.device))

    def parameter_std(self):
        return torch.cat([p.data.flatten() for p in self.online_network.parameters()]).std().item()

    def optimize_model(self):
        if len(self.replay_buffer) < self.batch_size:
            return

        self.optimizer.zero_grad()

        samples = self.replay_buffer.sample(self.batch_size).to(self.online_network.device)

        # state, action, r_ext, r_int, z_idx, next_state, died
        keys = ('z', 'next_state')

        z_idx, next_states = [samples[key] for key in keys]
        next_states = next_states.to(torch.float32)

        pred_z = self.online_network(next_states) # Pred_z zijn logits

        # Calc loss
        loss = self.loss_fn(pred_z, z_idx.long())
        loss.backward()
        clip_grad_norm_(self.online_network.parameters(), max_norm=1)

        self.optimizer.step()
        self.learn_step_counter += 1


