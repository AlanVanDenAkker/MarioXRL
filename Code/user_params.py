"""
Every particiapnt can seleced a user-name that was not selected yet.
"""
import random

# Indicate the nickname by which the participant likes to correspond to the researcher.
nick_name = 'User'

# Indicate how many round this user will play.
nr_runs = 4

# Indicate whether someone is part of the control group
if random.random() < 0.6:
    print('Participant is in Feedback group.')
    control = False
else:
    print('Participant is in Control group.')
    control = True

NickName_txt_path = './replays/NickName_emtpy_for_git.txt'

def register_nickname():
    # Check length
    if len(nick_name) > 10:
        raise ValueError("Nickname may not be longer than 10 characters.")

    # Check characters (only letters and numbers)
    if not nick_name.isalnum():
        raise ValueError("Nickname may only contain letters and numbers (no spaces or special characters).")

    # Open file
    try:
        with open(NickName_txt_path, 'r', encoding='utf-8') as f:
            existing = [line.strip() for line in f]
    except FileNotFoundError:
        existing = []

    # Make case-insensitive comparison list
    existing_lower = [name.lower() for name in existing]

    # Check if nickname already exists (case-insensitive)
    if nick_name.lower() in existing_lower:
        raise ValueError(f"Nickname '{nick_name}' is already taken.")

    # Add nickname
    with open(NickName_txt_path, 'a', encoding='utf-8') as f:
        f.write(nick_name + '\n')


