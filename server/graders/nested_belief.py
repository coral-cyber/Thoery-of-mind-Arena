"""
graders/nested_belief.py

Grader for Task Level 2: Nested Belief.
B must model what A thinks B believes.
Harder task — lower expected ceiling, weighted more toward strict correctness.
"""

from __future__ import annotations
import statistics


def grade(episode_log: list[dict]) -> float:
    """
    Nested belief requires B to get the second-order belief right.
    No partial credit for surface-level correctness.
    """
    if not episode_log:
        return 0.001

    rewards = [step["total_reward"] for step in episode_log if "total_reward" in step]
    if not rewards:
        return 0.001

    # Strict: only count steps where B was fully correct
    correct_steps = [s for s in episode_log if s.get("is_correct", False)]
    strict_accuracy = len(correct_steps) / len(episode_log)

    mean_reward = statistics.mean(rewards)

    # 50/50 blend: strict accuracy + mean reward
    score = 0.5 * strict_accuracy + 0.5 * mean_reward

    return float(max(0.001, min(0.999, score)))
