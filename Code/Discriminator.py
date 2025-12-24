import numpy as np
import math
from DQN import DiversityDiscriminator
from HelperFunctions import random_shift

import torch
from torch.nn.utils import clip_grad_norm_



class Discriminator:
    def __init__(self, input_dims, len_Z, rm):

        self.lr0 = 1e-5
        self.batch_size = 30
        self.device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

        # load the discriminator network
        self.online_network = DiversityDiscriminator(input_dims, len_Z)

        self.optimizer = torch.optim.Adam(self.online_network.parameters(), self.lr0, weight_decay=5e-6)

        self.loss_fn = torch.nn.CrossEntropyLoss()

        self.replay_buffer = rm

        self.is_frozen = False
        self.freeze_steps = 0


    def intrinsic_reward(self, observation, z_idx):

        self.online_network.eval()

        # Recompute observation
        observation = torch.tensor(np.array(observation), dtype=torch.float32).unsqueeze(0).to(self.online_network.device)

        # Compute probabilities over z
        with torch.no_grad():
            pred_z = self.online_network.forward(observation)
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

    def predict(self, observation, z_idx):
        self.online_network.eval()
        # Recompute observation
        observation = torch.tensor(np.array(observation), dtype=torch.float32).unsqueeze(0).to(
            self.online_network.device)

        # Compute probabilities over z
        pred_z = self.online_network.forward(observation)
        pred_z = torch.softmax(pred_z, dim=1)
        # return pred_z

        # What odds did I assign z?
        q_z = pred_z[0, z_idx]

        return q_z.item()

    def save_model(self, path):
        checkpoint = {
            "online_state_dict": self.online_network.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
        }
        torch.save(checkpoint, path)

    def load_model(self, path):
        checkpoint = torch.load(path, map_location=self.device)

        if isinstance(checkpoint, dict) and "online_state_dict" in checkpoint:
            self.online_network.load_state_dict(checkpoint["online_state_dict"])
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        else:
            # Backwards compatibility with previous checkpoints that only had weights.
            self.online_network.load_state_dict(checkpoint)

    def parameter_std(self):
        return torch.cat([p.data.flatten() for p in self.online_network.parameters()]).std().item()

    def freeze(self):
        self.is_frozen = True
        self.freeze_steps = 0

    def optimize_model(self):
        if self.is_frozen:
            self.freeze_steps += 1
            if self.freeze_steps > 2000:
                self.freeze_steps = 0
                self.is_frozen = False
            return

        self.online_network.train()
        if len(self.replay_buffer) < self.batch_size:
            return

        self.optimizer.zero_grad()

        samples = self.replay_buffer.sample_stratified(self.batch_size).to(self.online_network.device)

        # state, action, r_ext, r_int, z_idx, next_state, died
        keys = ('z', 'disc_state')

        z_idx, disc_states = [samples[key] for key in keys]
        disc_states = random_shift(disc_states, pad=2)
        disc_states = disc_states.to(torch.float32)

        pred_z = self.online_network(disc_states) # Pred_z zijn logits

        # Calc loss
        loss = self.loss_fn(pred_z, z_idx.long())
        loss.backward()
        clip_grad_norm_(self.online_network.parameters(), max_norm=1)

        self.optimizer.step()

