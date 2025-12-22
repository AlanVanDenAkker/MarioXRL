import numpy as np
import os
import cv2
cv2.setNumThreads(0)
cv2.ocl.setUseOpenCL(False)

from tensordict import TensorDict
from torchrl.data import TensorDictReplayBuffer, LazyMemmapStorage
import torch
import torch.nn.functional as F
import random

def save_step_data(episode, step, state, color_image, importance, q_values=None, save_dir="recordings"):
    """
    Sla relevante informatie per stap op voor latere XAI-analyse.
    """
    os.makedirs(save_dir, exist_ok=True)
    np_dir = os.path.join(save_dir, "states")
    img_dir = os.path.join(save_dir, "visuals")
    os.makedirs(np_dir, exist_ok=True)
    os.makedirs(img_dir, exist_ok=True)
    # Grayscale frame opslaan

    np.save(os.path.join(np_dir, f"ep{episode:02d}_st{step:05d}.npy"), state)

    # 2. Color image for presentation
    cv2.imwrite(os.path.join(img_dir, f"ep{episode:02d}_st{step:05d}.png"), cv2.cvtColor(color_image, cv2.COLOR_RGB2BGR))

    # 3. Return dict to later create a dataframe
    q_values_serializable = None if q_values is None else np.asarray(q_values).tolist()
    q_value = q_values.max().item()
    action = q_values.argmax().item()

    return {
        "episode": episode,
        "step": step,
        "state_file": f"states/ep{episode:02d}_st{step:05d}.npy",
        "image_file": f"visuals/ep{episode:02d}_st{step:05d}.png",
        "action": action,
        'q_value': q_value,
        "importance": importance,
        "q_values": q_values_serializable
    }


def get_timelimit(env):
    from gym.wrappers import TimeLimit
    while not isinstance(env, TimeLimit):
        env = env.env
    return env._max_episode_steps

class replay_buffer:
    def __init__(self, len_Z):
        self.len_Z = len_Z
        replay_buffer_capacity = 400_000

        storage = LazyMemmapStorage(
            replay_buffer_capacity,
            # scratch_dir="/data/I6364558/torchrl_rb",
        )

        self.replay_buffer = TensorDictReplayBuffer(storage=storage)

        # Voor stratified sampling
        self.indices_by_z = {z: [] for z in range(len_Z)}
        self.next_idx = 0
        self.capacity = replay_buffer_capacity

    def store_in_memory(self, state, action, reward_ext, reward_int, z, next_state, disc_state, done):
        state_tensor = torch.tensor(np.array(state), dtype=torch.uint8)
        next_state_tensor = torch.tensor(np.array(next_state), dtype=torch.uint8)
        disc_state_tensor = torch.tensor(np.array(disc_state), dtype=torch.uint8)

        # Add to storage
        self.replay_buffer.add(TensorDict({
            "state": state_tensor,
            "action": torch.tensor(action),
            "reward_ext": torch.tensor(reward_ext, dtype=torch.float32),
            "reward_int": torch.tensor(reward_int, dtype=torch.float32),
            "z": torch.tensor(z, dtype=torch.float32),
            "next_state": next_state_tensor,
            "disc_state": disc_state_tensor,
            "done": torch.tensor(done)
        }, batch_size=[]))

        idx = self.next_idx
        self.next_idx = (self.next_idx + 1) % self.capacity

        for key in self.indices_by_z:
            if idx in self.indices_by_z[key]:
                self.indices_by_z[key].remove(idx)

        self.indices_by_z[int(z)].append(idx)

    def __len__(self):
        return len(self.replay_buffer)

    def sample(self, batch_size):
        return self.replay_buffer.sample(batch_size)

    def sample_stratified(self, batch_size):
        per_class = batch_size // self.len_Z
        total_indices = []

        for z in range(self.len_Z):
            bucket = self.indices_by_z[z]
            if len(bucket) > 0:
                total_indices.extend(random.sample(bucket, min(per_class, len(bucket))))

        return self.replay_buffer._storage[total_indices]


def prepare_disc_frame(frame):
    small = cv2.resize(frame, (32, 32), interpolation=cv2.INTER_AREA)
    small_blur = cv2.GaussianBlur(small, (3, 3), 0.2)

    return small_blur[None, ...]


def load_params_from_file(default_delta, default_r_target, path="./Code/params.txt"):
    delta_val = default_delta
    r_target_val = default_r_target

    try:
        with open(path, "r") as f:
            for line in f:
                if line.startswith("delta"):
                    delta_val = float(line.split("=")[1])
                elif line.startswith("R_target"):
                    r_target_val = float(line.split("=")[1])
    except:
        pass

    return delta_val, r_target_val


@torch.no_grad()
def random_shift(x, pad=1):
    if pad == 0:
        return x
    b, c, h, w = x.shape
    x = F.pad(x, (pad, pad, pad, pad), mode='constant')
    hp, wp = h + 2 * pad, w + 2 * pad

    offsets = torch.randint(-pad, pad + 1, size=(b, 2), device=x.device)

    yy = torch.arange(h, device=x.device).view(1, h, 1).expand(b, h, wp)
    yy = (yy + offsets[:, 0].view(b, 1, 1) + pad).clamp_(0, hp - 1)
    yy = yy.unsqueeze(1).expand(b, c, h, wp)
    x = x.gather(2, yy)

    xx = torch.arange(w, device=x.device).view(1, 1, w).expand(b, h, w)
    xx = (xx + offsets[:, 1].view(b, 1, 1) + pad).clamp_(0, wp - 1)
    xx = xx.unsqueeze(1).expand(b, c, h, w)
    x = x.gather(3, xx)

    return x


def run_eps_zero(env, agent, z, state):
    agent.epsilon = 0.0

    done = False
    steps = 0
    while not done:
        action = agent.choose_action(state, z)
        state, _, done, _ = env.step(action)
        steps += 1

    return steps

def epsilon_schedule(ep, z):

    # skill 1
    if z == 1:
        if ep < 18000:
            return 0.084
        if ep <= 22000:
            return 0.08 + 0.02 * (ep - 18000) / 4000
        if ep <= 26000:
            return 0.10 - 0.03 * (ep - 22000) / 4000
        if ep <= 40_000:
            return 0.07 - 0.02 * (ep - 26000) / (40000 - 26000)
        return 0.05

    # skill 0 & 2
    else:
        if ep < 18000:
            return 0.084
        if ep <= 21000:
            return 0.10
        if ep <= 26000:
            return 0.10 - 0.02 * (ep - 21000) / 5000
        if ep <= 40000:
            return 0.08 - 0.03 * (ep - 26000) / (40000 - 26000)
        return 0.05