import numpy as np
from gym import Wrapper, ObservationWrapper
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


class SliceObs(ObservationWrapper):
    def observation(self, obs):
        return obs[25:76, :]


def apply_wrappers(env):
    env = SkipFrame(env, skip=4)
    env = ResizeObservation(env, shape=84)
    env = GrayScaleObservation(env)
    env = SliceObs(env)
    env = FrameStack(env, num_stack=4, lz4_compress=True)
    env = TimeLimit(env, max_episode_steps=20000)
    return env

