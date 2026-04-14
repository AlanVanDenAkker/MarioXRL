"""
With this file, one is able to play the feeedback round with a keyboard.
"""

import csv
import os
import time

import gym_super_mario_bros
from nes_py.wrappers import JoypadSpace
from pyglet.window import key

from wrappers import apply_wrappers
from user_params import *
from Feedback_generator import write_explain_files, make_html


NO_RUN_MOVEMENT = [
    ["NOOP"],
    ["right"],
    ["right", "A"],
    ["left"],
    ["left", "A"],
    ["A"],
    ["down"],
]

action_dict = {i: a for i, a in enumerate(NO_RUN_MOVEMENT)}


class KeyboardMarioController:

    def __init__(self, window):
        self.window = window
        self.pressed = set()
        self.confirm_key = None

        # Attach pyglet event handlers to the game window
        self.window.push_handlers(
            on_key_press=self.on_key_press,
            on_key_release=self.on_key_release,
        )

    def on_key_press(self, symbol, modifiers):
        self.pressed.add(symbol)

        if symbol == key.ENTER:
            self.confirm_key = 996
        elif symbol == key.BACKSPACE:
            self.confirm_key = 997

    def on_key_release(self, symbol, modifiers):
        self.pressed.discard(symbol)

    def _current_action(self):
        left = key.LEFT in self.pressed
        right = key.RIGHT in self.pressed
        jump = (key.Z in self.pressed) or (key.SPACE in self.pressed)
        down = key.DOWN in self.pressed

        # Priority rules
        if down:
            return 6
        if right and jump:
            return 2
        if left and jump:
            return 4
        if jump:
            return 5
        if right:
            return 1
        if left:
            return 3
        return 0

    def get_action(self, previous_action=None):
        # Process window events so key states stay updated
        self.window.dispatch_events()
        return self._current_action()

    def get_confirmation(self):
        # Process events and return Enter/Backspace command once
        self.window.dispatch_events()
        value = self.confirm_key
        self.confirm_key = None
        return value


def save_csv(rows, path):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "action", "reward"])
        writer.writerows(rows)


feedback_folder = f"./replays/Participant_{nick_name}"
register_nickname()  # Check if nick name is already taken.

# --- ENV SETUP ---
env = gym_super_mario_bros.make("SuperMarioBros-1-1-v0")
env = JoypadSpace(env, NO_RUN_MOVEMENT)
env = apply_wrappers(env)

env.render()
window = env.unwrapped.viewer._window
window.set_size(700, 657)
window.set_location(400, 200)

controller = KeyboardMarioController(window)

run = 0
while run < nr_runs:

    if not os.path.exists(feedback_folder):
        os.mkdir(feedback_folder)
    if not os.path.exists(feedback_folder + "/first_round"):
        os.mkdir(feedback_folder + "/first_round")

    feedback_path = f"./replays/Participant_{nick_name}/first_round/run_{run+1}.csv"

    state = env.reset()

    done = False
    total_reward = 0
    metadata = []
    step = 0
    action = 0

    while not done:
        action = controller.get_action(action)

        state, reward, done, info = env.step(action)
        if action in [2, 4, 5]:
            reward -= 0.3
        reward /= 30
        total_reward += reward

        env.render()
        time.sleep(1 / 25)

        metadata.append((step, action, reward))
        step += 1

    print(f"Nr. of points achieved: {total_reward:.1f}.")
    print("Press Enter to save this run, or Backspace to discard it.")

    while True:
        action = controller.get_confirmation()

        if action == 996:
            save_csv(metadata, feedback_path)
            env.reset()
            time.sleep(1)
            run += 1
            break

        elif action == 997:
            env.reset()
            time.sleep(1)
            break

        time.sleep(0.01)


write_explain_files(participant=nick_name)
make_html(folder=f"./replays/Participant_{nick_name}/")

env.close()