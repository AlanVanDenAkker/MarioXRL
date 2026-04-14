# Explainable Reinforcement Learning for Human Performance Feedback in Super Mario Bros

This repository contains the code used for a thesis on explainable reinforcement learning (XRL) in Super Mario Bros.

The project focuses on training a diverse-start DQN (Double Deep Q-Network), which learns Q-values across a wide and varied state space.

Using the trained network (included in this repository), it is possible to play Super Mario Bros World 1-1 with a PS4 controller. After running a set number of episodes, a feedback report is generated. This includes a heatmap based on a surrogate model, as well as a video comparison.

The full thesis is also included in this repository and provides a detailed explanation of the methods and algorithms used.

<img src="feedback_report.gif" width="500">

## Installation

#### 1. Clone this repository
```bash
git clone https://github.com/AlanVanDenAkker/MarioRL.git
cd MarioRL
```

#### 2. Create a conda environment
The Python version used during this thesis was **3.11.0**. Other versions may also work, but they have not been tested.

```bash
conda create -n MarioRL python=3.11
conda activate MarioRL
```

#### 3. Install the dependencies
```bash
pip install -r requirements.txt
```
## Training
All code should be executed with the working directory set to the project root (i.e. the directory above `./Code`).

The diverse-start DQN agent can be trained by simply running the `main.py` script.

Please note that training a Mario agent takes time. The current model, trained for 65,000 episodes, took around 3 days on an NVIDIA RTX A5000 with 255 GB RAM.

## Receiving Feedback
Again, all code should be executed with the working directory set to the project root (i.e. the directory above `./Code`).

The game can be played using a PlayStation 4 controller via `Feedback_round.py`.  
For users who do not have a PS4 controller, a keyboard version is available in `Feedback_round_keyboard.py`.

Follow these steps to run the feedback generator:

1. Choose a nickname in `user_params.py`.
2. Make sure the nickname has not been used before (used nicknames are tracked in `NickName_empty_for_git.txt` in the `replays` directory).
3. Run either `Feedback_round.py` or `Feedback_round_keyboard.py` and play the required number of episodes (`n` in `user_params.py`).
4. After completing the episodes, feedback will automatically be generated in the `replays` directory under your nickname.
5. Open that folder and click on `report.html`.

### Keyboard Controls
- Left / Right arrows: move
- Z or Space: jump
- Down arrow: crouch
- Enter: save run after the episode
- Backspace: discard run after the episode

### Example Overview

For a visual illustration of the states and feedback, see the example below.

<img src="example_preview.gif" width="500">



## Acknowledgements
This project builds upon and extends the work from:
https://github.com/Sourish07/Super-Mario-Bros-RL

The original codebase was used as a starting point, but has been significantly modified to fit the research objectives of this project.