"""End-effector policy adapter."""
import importlib

import numpy as np


def get_model(usr_args):
    factory = usr_args.get("model_factory")
    if not factory:
        raise ValueError("Set model_factory to 'your_module:load_model' in deploy_policy.yml")
    module, name = factory.split(":", 1)
    return getattr(importlib.import_module(module), name)(usr_args)


def eval(TASK_ENV, model, observation):
    # predict() owns preprocessing and returns an absolute world-frame EEF chunk:
    # [left xyz, left quaternion wxyz, left grip, right xyz, right quaternion wxyz, right grip].
    actions = np.atleast_2d(np.asarray(model.predict(
        observation=observation,
        state=TASK_ENV.get_eef_state(),
        instruction=TASK_ENV.get_instruction(),
    ), dtype=float))
    if actions.ndim != 2 or actions.shape[1] != 16 or not len(actions):
        raise ValueError("Policy.predict must return a non-empty (T, 16) EEF action array")
    for action in actions:
        if TASK_ENV.eval_success or TASK_ENV.take_action_cnt >= TASK_ENV.step_lim:
            break
        TASK_ENV.take_action(action, action_type="eef")


def reset_model(model):
    model.reset()
