"""
training/reward_fn.py — Reward Function for TRL/GRPO

Used when GRPO trainer calls reward_fn(prompts, completions) directly,
without needing the HTTP env loop.

GRPO is cleaner than PPO for this task:
- No value network needed
- Group-relative scoring: batch of completions, normalised reward
- Meta uses GRPO for Llama post-training

Usage in GRPOTrainer:
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=[tom_reward_fn],
        ...
    )
"""

from __future__ import annotations
import json
import re
import logging

logger = logging.getLogger(__name__)

# Ground truth lookup: world_id → a_true_belief
# Populated at training time by passing world metadata alongside prompts.
# In practice, store this in the dataset's "metadata" field.
_WORLD_CACHE: dict[str, dict] = {}


def register_world(world_id: str, a_true_belief: dict) -> None:
    """Register a world state so reward_fn can look up ground truth."""
    _WORLD_CACHE[world_id] = a_true_belief


def tom_reward_fn(prompts: list[str], completions: list[str], **kwargs) -> list[float]:
    """
    Reward function compatible with TRL GRPOTrainer.

    Args:
        prompts:     List of prompt strings sent to the model.
        completions: List of model completions (one per prompt).
        **kwargs:    May include 'world_ids' list from dataset metadata.

    Returns:
        List of scalar rewards in [0.001, 0.999].
    """
    world_ids: list[str | None] = kwargs.get("world_ids", [None] * len(prompts))
    rewards = []

    for prompt, completion, world_id in zip(prompts, completions, world_ids):
        reward = _score_completion(completion, world_id)
        rewards.append(reward)

    return rewards


def _score_completion(completion: str, world_id: str | None) -> float:
    """
    Score a single completion.

    1. Parse JSON from completion
    2. Extract predicted action
    3. Compare against ground truth (from world cache or prompt parse)
    4. Add reasoning step bonus
    5. Clip to safe range
    """
    # ── Parse model output ──
    try:
        clean = completion.strip().replace("```json", "").replace("```", "").strip()
        data = json.loads(clean)
    except (json.JSONDecodeError, ValueError):
        # Failed parse → zero reward (clipped to min)
        logger.debug(f"Parse failure on completion: {completion[:100]}")
        return 0.001

    predicted_loc = data.get("predicted_a_belief", {}).get("ball_location")
    action = data.get("action", "")
    reasoning_steps = data.get("reasoning", [])

    # ── Ground truth lookup ──
    if world_id and world_id in _WORLD_CACHE:
        a_true_belief = _WORLD_CACHE[world_id]
        true_loc = a_true_belief.get("ball_location")
    else:
        # Fallback: try to extract from prompt text
        true_loc = _extract_true_belief_from_prompt(completion)

    # ── Base reward ──
    base = 0.0
    if predicted_loc and true_loc and predicted_loc == true_loc:
        base = 1.0
    elif action and true_loc:
        # Partial: action matches belief even if belief field is wrong
        action_loc = "box" if action == "look_in_box" else "basket"
        if action_loc == true_loc:
            base = 0.7   # partial credit — right action, may have wrong belief label

    # ── Step bonus ──
    step_bonus = 0.0
    for step in reasoning_steps:
        if step.get("direction") == "correct":
            step_bonus += 0.1

    total = base + step_bonus
    return float(max(0.001, min(0.999, total)))


def _extract_true_belief_from_prompt(text: str) -> str | None:
    """
    Last-resort: try to parse what A believed from the completion context.
    This is a heuristic fallback — ideally always pass world_id.
    """
    # Look for patterns like "A believes the ball is in: box"
    match = re.search(r"A believes the ball is in:\s*(box|basket)", text, re.IGNORECASE)
    if match:
        return match.group(1).lower()
    return None
