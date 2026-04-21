"""
graders/false_belief.py

Grader for Task Level 1: False Belief.
Called by the OpenEnv harness at episode end to produce a scalar score [0,1].

Grader contract (same as SepsisPilot):
  - Receives episode_log: list of per-step reward dicts
  - Returns float in (0.001, 0.999)
"""

from __future__ import annotations
import statistics


def grade(episode_log: list[dict]) -> float:
    """
    Aggregate per-step rewards into a single episode score.

    Strategy:
    - Mean of all per-step total_rewards
    - Bonus if majority of false-belief scenarios were handled correctly
    - Clip to safe range (grader score boundary fix — same as SepsisPilot)
    """
    if not episode_log:
        return 0.001

    rewards = [step["total_reward"] for step in episode_log if "total_reward" in step]
    if not rewards:
        return 0.001

    base_score = statistics.mean(rewards)

    # Bonus: what % of false-belief scenarios did B get right?
    fb_steps = [s for s in episode_log if s.get("is_false_belief_scenario", False)]
    if fb_steps:
        fb_correct = sum(1 for s in fb_steps if s.get("is_correct", False))
        fb_accuracy = fb_correct / len(fb_steps)
        # Weight: 70% mean reward, 30% false-belief accuracy
        score = 0.7 * base_score + 0.3 * fb_accuracy
    else:
        score = base_score

    # Safe clamp — prevents grader boundary errors
    return float(max(0.001, min(0.999, score)))
