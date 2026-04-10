import numpy as np
import pandas as pd
import random
import os
import cv2
import gym_super_mario_bros
# import matplotlib.pyplot as plt
from PIL import Image
import time

import torch.nn.functional as F
from nes_py.wrappers import JoypadSpace
from statistics import median

from wrappers import apply_wrappers
import torch

from State_builder import make_state

NO_RUN_MOVEMENT = [
    ["NOOP"],
    ["right"],
    ["right", "A"],
    ["left"],
    ["left", "A"],
    ["A"],
    ['down']
]

pipes = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 5, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 6, 6, 6]
high_ground1 = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 3, 3, 3, 1, 0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 4, 4, 4, 4, 4, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
high_ground2 = [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 5, 5, 2, 2, 2, 2, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 5, 5, 5, 2, 2, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 3, 3, 3, 3, 4, 5, 5, 5, 5, 5, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0, 3, 3, 3, 3]
big_mario1 = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 3, 0, 0, 0, 0, 5, 5, 5, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
big_mario2 = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 5, 5, 5, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 2, 2, 2, 2, 1, 1, 1, 1, 1, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0]
after_pipe = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
star_small = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 5, 5, 5]
star_big = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 3, 3, 3, 3, 3, 3, 3, 3, 0, 0, 0, 0, 0, 5, 5, 5, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 3, 3, 3, 3, 3, 3, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 5, 5, 5, 0, 0, 0, 0, 0, 0, 0, 3, 3, 3, 0, 0, 0, 0, 0, 0, 0, 5, 5, 5, 5]
turtle1 = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 5, 5, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 0, 0, 0, 0, 0, 0]
turtle2 = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 3, 3, 3, 0, 0, 0, 5, 5, 5, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1]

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

def init_env(env, loc = None):
    state = env.reset()
    actions = []

    if loc is None:
        rd_nr = random.random()
    else:
        rd_nr = 2.0

    if rd_nr < 0.05 or loc == "pipes":
        actions = pipes
        where_init = "pipes"

    elif rd_nr < 0.08 or loc == "high_ground1":
        actions = high_ground1
        where_init = "high_ground1"

    elif rd_nr < 0.11 or loc == "high_ground2":
        actions = high_ground2
        where_init = "high_ground2"

    elif rd_nr < 0.16 or loc == "big_mario1":
        actions = big_mario1
        where_init = "big_mario1"

    elif rd_nr < 0.21 or loc == "after_pipe":
        actions = after_pipe
        where_init = "after_pipe"

    elif rd_nr < 0.225 or loc == "star_small":
        actions = star_small
        where_init = "star_small"

    elif rd_nr < 0.245 or loc == "star_big":
        actions = star_big
        where_init = "star_big"

    elif rd_nr < 0.275 or loc == "big_mario2":
        actions = big_mario2
        where_init = "big_mario2"

    elif rd_nr < 0.295 or loc == "turtle1":
        actions = turtle1
        where_init = "turtle1"

    elif rd_nr < 0.305 or loc == "turtle2":
        actions = turtle2
        where_init = "turtle2"

    if rd_nr >= 0.305:
        special = False
        where_init = "Normal"
    else:
        special = True

    for action in actions:
        if action > 20:
            action = 0

        state, reward, done, info = env.step(action)
        # env.render()
        # time.sleep(1/100)
        if done:
            break

    return env, state, special, where_init

def run_eps_zero(env, agent, runs=10):
    agent.epsilon = 0.05

    rewards = []

    for run in range(runs):
        state = env.reset()

        done = False
        steps = 0
        total_reward = 0
        while not done:
            action = agent.choose_action(state)
            state, reward, done, _ = env.step(action)
            if action in [2, 4, 5]:
                reward -= 0.3
            steps += 1
            total_reward += (reward / 30)
        rewards.append(total_reward)

    return median(rewards)


def set_env_to_state(actions):
    # --- ENV SETUP ---
    env = gym_super_mario_bros.make('SuperMarioBros-1-1-v0')
    env = JoypadSpace(env, NO_RUN_MOVEMENT)
    env = apply_wrappers(env)

    state = env.reset()

    done = False

    for action in actions:
        if action > 20:
            action = 0

        state, reward, done, info = env.step(action)
        # env.render()
        if done:
            break

    return env, state

def record_human(env, actions, out_path, fps=15, n_steps=None):
    if n_steps is not None:
        actions = actions[:n_steps]

    frame = env.render(mode="rgb_array")
    h, w, _ = frame.shape

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

    for _ in range(50):
        frame = env.render(mode="rgb_array")
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

    for a in actions:
        frame = env.render(mode="rgb_array")
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        env.step(int(a))

    writer.release()
    env.close()

def record_RL(env, state, agent, out_path, fps=15, n_steps=1e8):
    agent.epsilon = 0.05
    died = False
    frame = env.render(mode="rgb_array")
    h, w, _ = frame.shape

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

    for _ in range(50):
        frame = env.render(mode="rgb_array")
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

    for _ in range(int(n_steps)):
        q_values = agent.get_q_values(state)
        action = np.argmax(q_values.cpu().detach().numpy())

        frame = env.render(mode="rgb_array")
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

        state, _, done, info = env.step(action)
        if done:
            if not info['flag_get']:
                died = True
            break

    writer.release()

    return died

def blur_patch(state, x, y, patch_size=20, k=5):
    s = state.copy()
    for f in range(4):
        # print(y-patch_size/2, y+patch_size/2, x-patch_size/2, x+patch_size/2)
        patch = s[f, max(int(y-patch_size/2), 0):min(int(y+patch_size/2), 84),
        max(int(x-patch_size/2), 0):min(int(x+patch_size/2), 84)]
        blurred = cv2.GaussianBlur(patch, (k, k), sigmaX=5)
        s[f, max(int(y-patch_size/2), 0):min(int(y+patch_size/2), 84),
        max(int(x-patch_size/2), 0):min(int(x+patch_size/2), 84)] = blurred
    return s


def make_x(img):
    x = torch.from_numpy(img).long()
    x = torch.nn.functional.one_hot(x, num_classes=15)
    x = x.permute(2, 0, 1).float().unsqueeze(0)
    return x


def get_saliency(q, q_p, a_star):
    P = torch.softmax(q, dim=0)
    Pp = torch.softmax(q_p, dim=0)
    delta_p = abs((P[a_star] - Pp[a_star]).item())
    other_q = torch.softmax(q[torch.arange(7) != a_star], dim=0)
    other_q_p = torch.softmax(q_p[torch.arange(7) != a_star], dim=0)
    KL = torch.nn.functional.kl_div(torch.log(other_q_p), other_q, reduction='sum')

    K = 1 / (1 + KL)
    S_f = (2 * K * delta_p) / (K + delta_p)
    return S_f


def explain_action(state_gray_orig, surrogate, a_star):
    img, _ = make_state(state_gray_orig)

    # Make a prediction for the q_values from the surrogate state
    x = make_x(img)

    with torch.no_grad():
        q = surrogate(x).squeeze()

    # Init saliency and find coors where non zero blocks are
    saliency = np.zeros((10, 10))
    coords = np.argwhere(img[:9] != 0)

    for coor in coords:
        c = tuple(coor)
        img_copy = np.copy(img)
        img_copy[c] = 0.
        x_copy = make_x(img_copy)
        with torch.no_grad():
            q_p = surrogate(x_copy).squeeze()

        saliency[c] = get_saliency(q, q_p, a_star)

    coords = np.argwhere(img[9:10] != 14)
    coords[:, 0] += 9

    for coor in coords:
        c = tuple(coor)
        img_copy = np.copy(img)
        img_copy[c] = 14.
        x_copy = make_x(img_copy)
        with torch.no_grad():
            q_p = surrogate(x_copy).squeeze()

        saliency[c] = get_saliency(q, q_p, a_star)

    return saliency


def save_saliency_plot(path, saliency, gameframe):
    import matplotlib.pyplot as plt

    saliency = cv2.resize(saliency, (gameframe.shape[1], gameframe.shape[0]))

    plt.figure(figsize=(6, 6))
    plt.imshow(gameframe, cmap='gray', interpolation='nearest')
    plt.imshow(saliency, cmap='jet', alpha=0.3, interpolation='nearest')
    plt.colorbar(label="Importance (0–1)", fraction=0.045)
    plt.axis('off')

    plt.savefig(path, bbox_inches="tight", pad_inches=0)
    plt.close()


@torch.no_grad()
def random_shift(x, pad=5):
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
