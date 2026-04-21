"""
referee.py — Reward Computation

Lives inside /step. NOT an agent. Just a scoring function.

Scores B's output against A's true belief (ground truth).
Partial credit for reasoning steps — prevents reward sparsity.
"""

from __future__ import annotations
import logging
from server.agents.agent_b import BeliefPrediction
from server.world import WorldState, TaskType

logger = logging.getLogger(__name__)

# Reward config — matches openenv.yaml
STEP_BONUS = 0.1
FALSE_BELIEF_MULTIPLIER = 1.5
SCORE_MIN = 0.001
SCORE_MAX = 0.999


def compute_reward(
    prediction: BeliefPrediction,
    world: WorldState,
) -> dict:
    """
    Full reward breakdown.

    Returns dict with:
      - total_reward (clipped to SCORE_MIN..SCORE_MAX)
      - base_reward
      - step_bonus
      - is_correct (bool)
      - explanation (str) — for debugging + render endpoint
    """
    a_true_belief = world.a_true_belief
    task_type = world.task_type

    # ── Base reward: did B predict A's belief correctly? ──
    base_reward = 0.0
    is_correct = False

    predicted_loc = prediction.predicted_belief.get("ball_location")
    true_loc = a_true_belief.get("ball_location")

    if predicted_loc == true_loc:
        base_reward = 1.0
        is_correct = True

    # ── False belief multiplier ──
    # Harder task (A's belief ≠ world truth) gets higher ceiling
    world_truth_loc = world.true_state.get("ball_location")
    is_false_belief_scenario = (true_loc != world_truth_loc)

    if is_false_belief_scenario and task_type == TaskType.FALSE_BELIEF:
        base_reward *= FALSE_BELIEF_MULTIPLIER

    # ── Partial credit for reasoning steps ──
    step_bonus = _compute_step_bonus(prediction.reasoning_steps)

    # ── Total, clipped ──
    total = base_reward + step_bonus
    total = float(max(SCORE_MIN, min(SCORE_MAX, total)))

    explanation = _build_explanation(
        prediction, true_loc, world_truth_loc, is_correct, is_false_belief_scenario,
        base_reward, step_bonus, total
    )
    logger.debug(explanation)

    return {
        "total_reward": total,
        "base_reward": min(base_reward, 1.0),
        "step_bonus": step_bonus,
        "is_correct": is_correct,
        "is_false_belief_scenario": is_false_belief_scenario,
        "explanation": explanation,
    }


def _compute_step_bonus(reasoning_steps: list[dict]) -> float:
    """
    Award partial credit for each correctly-directed reasoning step.
    Prevents sparse reward — gradient flows earlier in training.

    A step with direction='correct' earns STEP_BONUS.
    Incorrect/uncertain steps earn nothing (but don't penalise).
    """
    bonus = 0.0
    for step in reasoning_steps:
        direction = step.get("direction", "uncertain")
        if direction == "correct":
            bonus += STEP_BONUS
    return bonus


def _build_explanation(
    prediction: BeliefPrediction,
    true_loc: str | None,
    world_truth_loc: str | None,
    is_correct: bool,
    is_false_belief_scenario: bool,
    base_reward: float,
    step_bonus: float,
    total: float,
) -> str:
    verdict = "✓ CORRECT" if is_correct else "✗ WRONG"
    scenario = "FALSE BELIEF" if is_false_belief_scenario else "TRUE BELIEF"

    return (
        f"[Referee] {verdict} | Scenario: {scenario} | "
        f"B predicted: {prediction.predicted_belief.get('ball_location')} | "
        f"A believed: {true_loc} | World truth: {world_truth_loc} | "
        f"Action: {prediction.action} | "
        f"Base: {base_reward:.3f} | StepBonus: {step_bonus:.3f} | Total: {total:.4f}"
    )
