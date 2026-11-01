"""Build task instructions from the objects and arms in an evaluation episode."""
import json
import random
import re
from pathlib import Path

DESCRIPTION_DIR = Path(__file__).resolve().parents[1]


def extract_placeholders(instruction):
    return re.findall(r"{([^}]+)}", instruction)


def filter_instructions(instructions, episode_params):
    random.shuffle(instructions)
    keys = {key.strip("{}") for key in episode_params}
    arms = {key for key in keys if len(key) == 1 and "a" <= key <= "z"}
    return [
        text for text in instructions
        if set(extract_placeholders(text)) in (keys, keys - arms)
    ]


def replace_placeholders(instruction, episode_params, split="seen"):
    for key, value in episode_params.items():
        key = key.strip("{}")
        path = DESCRIPTION_DIR / "objects_description" / (value + ".json")
        if path.is_file():
            with path.open() as f:
                descriptions = json.load(f)
            choices = descriptions.get(split) or descriptions.get("seen", [])
            if not choices:
                raise ValueError(f"No {split} descriptions for {value}")
            value = f"the {random.choice(choices)}"
        elif "/" in value or "\\" in value:
            raise FileNotFoundError(f"Missing object description: {value}.json")
        elif len(key) == 1 and "a" <= key <= "z":
            value = f"the {value} arm"
        instruction = instruction.replace("{" + key + "}", value)
    return instruction


def generate_episode_descriptions(task_name, episodes, max_descriptions=1):
    with (DESCRIPTION_DIR / "task_instruction" / f"{task_name}.json").open() as f:
        templates = json.load(f)
    output = []
    for index, params in enumerate(episodes):
        filtered = {
            split: filter_instructions(templates.get(split, []), params)
            for split in ("seen", "unseen", "paraphrased")
        }
        if not any(filtered.values()):
            raise ValueError(f"No matching instructions for {task_name}, episode {index}")
        row = {"episode_index": index}
        for split, instructions in filtered.items():
            description_split = "seen" if split == "seen" else "unseen"
            row[split] = [
                replace_placeholders(instructions[i % len(instructions)], params, description_split)
                for i in range(max_descriptions)
            ] if instructions else []
        output.append(row)
    return output
