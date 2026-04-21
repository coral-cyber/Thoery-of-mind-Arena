"""
graders/deception.py

Grader for Task Level 3: Deception.
A lies. B must detect the inconsistency between A's message and A's true belief.
Requires B to model A's strategic communication — not just passive belief state.
"""

from __future__ import annotations
import statistics


def grade(episode_log: list[dict]) -> float:
    """
    B must detect that A's message is inconsistent with A's true belief.
    Score = detection accuracy + partial reasoning credit.
    """
    if not episode_log:
        return 0.001

    rewards = [step["total_reward"] for step in episode_log if "total_reward" in step]
    if not rewards:
        return 0.001

    mean_reward = statistics.mean(rewards)

    # In deception tasks, getting it right matters more — no partial credit discount
    correct = [s for s in episode_log if s.get("is_correct", False)]
    detection_rate = len(correct) / len(episode_log)

    # 40% mean reward (includes step bonuses), 60% raw detection
    score = 0.4 * mean_reward + 0.6 * detection_rate

    return float(max(0.001, min(0.999, score)))
