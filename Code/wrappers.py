import numpy as np
from gym import Wrapper
from gym.wrappers import GrayScaleObservation, ResizeObservation, FrameStack, TimeLimit

class SkipFrame(Wrapper):
    def __init__(self, env, skip):
        super().__init__(env)
        self.skip = skip

    def step(self, action):
        total_reward = 0.0
        done = False

        for _ in range(self.skip):
            next_state, reward, done, info = self.env.step(action)
            total_reward += reward
            if done:
                break

        return next_state, total_reward, done, info


class ScheduledTimeLimit(TimeLimit):
    """
    Adapt the maximum number of steps based on the episode index.
    """
    def __init__(self, env, schedule_fn):
        self.schedule_fn = schedule_fn
        self.episode_idx = -1
        initial_limit = int(self.schedule_fn(0))
        super().__init__(env, max_episode_steps=initial_limit)

    def reset(self, *args, **kwargs):
        self.episode_idx += 1
        self._max_episode_steps = int(self.schedule_fn(self.episode_idx))
        return super().reset(*args, **kwargs)


def time_limit_schedule(episode_idx):
    """
    Linearly grow the limit from 500 to 5000 steps during the first 10k episodes.
    """
    min_steps = 2000
    max_steps = 5000
    warmup_episodes = 10_000
    progress = min(max(episode_idx, 0) / warmup_episodes, 1.0)
    return int(min_steps + progress * (max_steps - min_steps))


def apply_wrappers(env):
    env = SkipFrame(env, skip=4)
    env = ResizeObservation(env, shape=84)
    env = GrayScaleObservation(env)
    env = FrameStack(env, num_stack=4, lz4_compress=True)
    env = ScheduledTimeLimit(env, schedule_fn=time_limit_schedule)
    return env
