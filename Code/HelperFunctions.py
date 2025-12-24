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
            scratch_dir="/data/I6364558/torchrl_rb",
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

    def skill_percentages(self):
        total = sum(len(v) for v in self.indices_by_z.values())

        if total == 0:
            return {z: 0.0 for z in self.indices_by_z}

        return {
            z: round(len(self.indices_by_z[z]) / total, 3)
            for z in self.indices_by_z
        }


def prepare_disc_frame(frame):
    small = cv2.resize(frame, (32, 32), interpolation=cv2.INTER_AREA)
    small_blur = cv2.GaussianBlur(small, (3, 3), 0.2)

    return small_blur[None, ...]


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
    agent.set_epsilon(0.0)

    done = False
    steps = 0
    while not done:
        action = agent.choose_action(state, z)
        state, _, done, _ = env.step(action)
        steps += 1

    return steps

class EpsScheduler:
    def __init__(self):
        # per skill (z = 0,1,2)
        self.last_improve = [0, 0, 0]
        self.bump_end = [0, 0, 0]

        # rolling window per skill
        self.recent_ext = [[], [], []]
        self.window = 2000

        self.manual_bump_end = [0, 0, 0]

    def _base_eps(self, ep):
        if ep < 2000:
            return 0.20 - 0.08 * ep / 2000
        if ep < 20000:
            return 0.12 - 0.04 * (ep - 2000) / 18000
        if ep < 30000:
            return 0.08 - 0.03 * (ep - 20000) / 10000
        return 0.05

    def get_epsilon(self, ep, z, last_ext=None):
        base = self._base_eps(ep)

        # update recente extrinsic reward
        if last_ext is not None:
            buf = self.recent_ext[z]
            buf.append(last_ext)
            if len(buf) > self.window:
                buf.pop(0)

            if last_ext >= max(buf):
                self.last_improve[z] = ep

        # stagnatie bump
        if (
            ep - self.last_improve[z] >= 1000
            and base <= 0.08
            and ep >= self.bump_end[z]
        ):
            self.bump_end[z] = ep + 500

        eps = base

        # stagnatie epsilon
        if ep < self.bump_end[z]:
            eps = min(eps + 0.05, 0.15)

        if ep < self.manual_bump_end[z]:
            eps = min(eps + 0.03, 0.15)

        return eps

    def boost_skill(self, ep, z, duration=300):
        """
        Give skill z a small temporary epsilon boost.
        Intended for collapse recovery.
        """
        self.manual_bump_end[z] = max(
            self.manual_bump_end[z],
            ep + duration
        )


class SkillCollapseMonitor:
    def __init__(self, collapse_th=0.80, patience=3):
        self.collapse_th = collapse_th
        self.patience = patience
        self.ratio_history = []
        self.skill_history = []

    def update(self, ratios: dict):
        dom_skill = max(ratios, key=ratios.get)
        max_ratio = ratios[dom_skill]

        self.ratio_history.append(max_ratio)
        self.skill_history.append(dom_skill)

        if len(self.ratio_history) > self.patience:
            self.ratio_history.pop(0)
            self.skill_history.pop(0)

        collapsed = (
            len(self.ratio_history) == self.patience
            and all(r > self.collapse_th for r in self.ratio_history)
            and all(s == self.skill_history[0] for s in self.skill_history)
        )

        return collapsed, dom_skill



