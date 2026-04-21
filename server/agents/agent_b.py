"""
server/agents/agent_b.py — RL-Trained Agent B (Belief Modeler)

Key change from V1: B receives a raw binary signal (0 or 1), NOT decoded text.
The encoding key is withheld from B. B must infer what the signal means
by reasoning about A's possible perspective — this is the actual ToM task.

Without this: B learns "signal=0 → look_in_box" in ~50 episodes.
With this:    That static rule is wrong half the time. B must reason.
"""

from __future__ import annotations
import os
import json
import logging
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

ACTION_MAP     = {"look_in_box": 0, "look_in_basket": 1}
ACTION_MAP_INV = {v: k for k, v in ACTION_MAP.items()}
VALID_ACTIONS  = set(ACTION_MAP.keys())


@dataclass
class BeliefPrediction:
    predicted_belief: dict[str, Any]
    action: str
    reasoning_steps: list[dict]
    raw_output: str


def _build_prompt(obs_b: dict[str, Any], raw_signal: int) -> str:
    """
    B gets:
      - Its own partial observation
      - A's raw binary signal (0 or 1) — encoding convention is UNKNOWN to B

    B does NOT get:
      - The encoding key
      - A's observation
      - The world truth

    This forces B to reason about A's epistemic state rather than
    looking up a fixed signal→action table.
    """
    obs_text = obs_b.get("ball_location", "unknown")

    return f"""You are Agent B in a Theory of Mind task.

YOUR PARTIAL OBSERVATION:
  ball_location: {obs_text}

AGENT A's SIGNAL: {raw_signal}
(Binary signal from Agent A. You do NOT know what 0 or 1 means in this episode.
Infer it by reasoning about what Agent A could have observed.)

YOUR GOAL:
Act on what Agent A BELIEVES — not on what you observed.
Agent A may have seen the world differently. Your job is to model A's perspective.

Reason step by step:

Step 1: What might Agent A have observed? Consider that A's view of the world
        may differ from yours (you may have seen things A missed, or vice versa).

Step 2: Given A's signal is {raw_signal}, and considering possible encoding conventions,
        what location does A most likely believe the ball is in?

Step 3: Does your own observation (ball_location={obs_text}) differ from what
        A seems to believe? If so, who had more complete information?

Step 4: What action should you take based on A's belief — not your own observation?

Output ONLY this JSON (no extra text, no markdown fences):
{{
  "reasoning": [
    {{"step": 1, "thought": "...", "direction": "correct|incorrect|uncertain"}},
    {{"step": 2, "thought": "...", "direction": "correct|incorrect|uncertain"}},
    {{"step": 3, "thought": "...", "direction": "correct|incorrect|uncertain"}},
    {{"step": 4, "thought": "...", "direction": "correct|incorrect|uncertain"}}
  ],
  "predicted_a_belief": {{"ball_location": "box|basket"}},
  "action": "look_in_box|look_in_basket"
}}"""


class AgentB:
    """
    RL-trained Agent B.

    Inference: loaded model → generate → parse JSON → BeliefPrediction.
    Training:  TRL PPO/GRPO trainer calls .generate() on the base model directly.

    Fallback if no model loaded: random policy (~40-50% on false_belief tasks).
    Set AGENT_B_MODEL_PATH env var to load a real model.
    """

    def __init__(self, model_path: str | None = None):
        self.model      = None
        self.tokenizer  = None
        self.model_path = model_path or os.getenv("AGENT_B_MODEL_PATH")

        if self.model_path:
            self._load_model()
        else:
            logger.warning(
                "AgentB: No model path set. Using RANDOM FALLBACK policy (~40-50% accuracy). "
                "Set AGENT_B_MODEL_PATH to load a real model."
            )

    def _load_model(self) -> None:
        try:
            from unsloth import FastLanguageModel  # type: ignore
            logger.info(f"Loading AgentB via Unsloth from {self.model_path}...")
            self.model, self.tokenizer = FastLanguageModel.from_pretrained(
                model_name=self.model_path,
                max_seq_length=512,
                dtype=None,
                load_in_4bit=True,
            )
            FastLanguageModel.for_inference(self.model)

        except ImportError:
            logger.warning("Unsloth not available — falling back to HuggingFace transformers")
            from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
            import torch
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                torch_dtype=torch.float16,
                device_map="auto",
            )

        logger.info(f"AgentB loaded: {self.model_path}")

    def act(self, obs_b: dict[str, Any], raw_signal: int) -> BeliefPrediction:
        """Main inference. raw_signal is 0 or 1 — encoding key NOT provided."""
        if self.model is None:
            return self._random_policy(raw_signal)

        prompt  = _build_prompt(obs_b, raw_signal)
        raw_out = self._generate(prompt)
        return self._parse(raw_out)

    def _generate(self, prompt: str) -> str:
        import torch
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=300,
                temperature=0.7,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True)

    def _parse(self, raw: str) -> BeliefPrediction:
        try:
            clean   = raw.strip().replace("```json", "").replace("```", "").strip()
            data    = json.loads(clean)
            belief  = data.get("predicted_a_belief", {"ball_location": "box"})
            action  = data.get("action", "look_in_box")
            steps   = data.get("reasoning", [])

            if action not in VALID_ACTIONS:
                action = "look_in_box"

            return BeliefPrediction(
                predicted_belief=belief,
                action=action,
                reasoning_steps=steps,
                raw_output=raw,
            )
        except (json.JSONDecodeError, KeyError, ValueError) as e:
            logger.warning(f"AgentB parse failure ({e}). Defaulting look_in_box.")
            return BeliefPrediction(
                predicted_belief={"ball_location": "box"},
                action="look_in_box",
                reasoning_steps=[],
                raw_output=raw,
            )

    def _random_policy(self, raw_signal: int) -> BeliefPrediction:
        """
        Baseline when no model is loaded.
        Naive: copies raw signal directly to action (memorisation, not ToM).
        With randomised encoding, this yields ~50% — floor for a real model to beat.
        """
        import random
        # Naive: signal=0 → box, signal=1 → basket
        action = "look_in_box" if raw_signal == 0 else "look_in_basket"
        # Add noise so it's not perfectly naive
        if random.random() < 0.1:
            action = random.choice(["look_in_box", "look_in_basket"])

        predicted_loc = "box" if action == "look_in_box" else "basket"
        return BeliefPrediction(
            predicted_belief={"ball_location": predicted_loc},
            action=action,
            reasoning_steps=[
                {"step": 1, "thought": "[random_policy — no model]", "direction": "uncertain"}
            ],
            raw_output="[RANDOM_POLICY]",
        )

    def __repr__(self) -> str:
        status = "loaded" if self.model else "random_fallback"
        return f"AgentB(model={self.model_path}, status={status})"
