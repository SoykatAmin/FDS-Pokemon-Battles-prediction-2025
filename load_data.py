import json
import os

def load_train_data(train_file_path):
    """
    Load training data from the JSONL file.
    """
    train_data = []
    print(f"Loading data from '{train_file_path}'...")
    try:
        with open(train_file_path, 'r') as f:
            for line in f:
                train_data.append(json.loads(line))
        print(f"Successfully loaded {len(train_data)} battles.")
    except FileNotFoundError:
        print(f"ERROR: Could not find the training file at '{train_file_path}'.")
        return None
    return train_data

def load_test_data(test_file_path):
    """
    Load test data from the JSONL file.
    """
    test_data = []
    try:
        with open(test_file_path, 'r') as f:
            for line in f:
                test_data.append(json.loads(line))
    except FileNotFoundError:
        print(f"ERROR: Could not find the test file at '{test_file_path}'.")
        return None
    return test_data

def inspect_first_battle(train_data):
    """
    Inspect the structure of the first battle.
    """
    if train_data:
        first_battle = train_data[0]
        battle_for_display = first_battle.copy()
        battle_for_display['battle_timeline'] = battle_for_display.get('battle_timeline', [])[:2]
        print("\n--- Structure of the first train battle: ---")
        print(json.dumps(battle_for_display, indent=4))
        if len(first_battle.get('battle_timeline', [])) > 3:
            print("    ...")
            print("    (battle_timeline has been truncated for display)")