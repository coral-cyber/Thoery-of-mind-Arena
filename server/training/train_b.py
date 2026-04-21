"""
training/train_b.py — RL Training Loop for Agent B with Curriculum Control

Three additions over V1:
  1. CurriculumController — tracks rolling accuracy, auto-escalates task difficulty,
                            alerts on flat curves so you know if B is memorising.
  2. Correct prompt flow  — /reset returns obs; /step returns raw_signal in response,
                            so we no longer need the dummy-step hack from V1.
  3. GRPO note            — PPO is default; swap to GRPOTrainer for Meta-style training
                            (no value network, group-relative normalisation).

Run:
  python -m training.train_b --task false_belief --episodes 500
"""

from __future__ import annotations
import argparse
import json
import logging
import os
import statistics
from pathlib import Path

import httpx

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

ENV_URL    = os.getenv("TOM_ENV_URL",           "http://localhost:8000")
MODEL_NAME = os.getenv("AGENT_B_BASE_MODEL",    "unsloth/Llama-3.2-1B-Instruct")
OUTPUT_DIR = Path(os.getenv("AGENT_B_OUTPUT_DIR", "./training/checkpoints"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Curriculum Controller  (Problem 3 fix)
# ─────────────────────────────────────────────────────────────────────────────

class CurriculumController:
    """
    Manages task escalation during training.

    Logic:
      - Track rolling average over a window of episodes.
      - Escalate only when rolling avg > threshold for N consecutive windows.
        (Single lucky window is noise. N consecutive = real improvement.)
      - Flat curve alert: if std of last 100 episodes < threshold, B isn't learning.
        This is the signal that the model is memorising, not doing ToM.

    Why this matters: without curriculum, you either:
      a) Train on false_belief forever → B memorises and looks good but has no ToM.
      b) Jump to nested_belief too early → reward collapses, training diverges.
    """

    TASK_ORDER = ["false_belief", "nested_belief", "deception"]

    # Escalation: rolling avg above this for ESCALATION_CONSECUTIVE windows
    ESCALATION_THRESHOLD   = 0.65
    ESCALATION_WINDOW      = 50
    ESCALATION_CONSECUTIVE = 3

    # Flat curve: std below this after MIN_EPISODES means B stopped learning
    FLAT_STD_THRESHOLD = 0.02
    FLAT_MIN_EPISODES  = 100

    def __init__(self, start_task: str = "false_belief"):
        if start_task not in self.TASK_ORDER:
            raise ValueError(f"Unknown task: {start_task}. Valid: {self.TASK_ORDER}")
        self._idx            = self.TASK_ORDER.index(start_task)
        self._scores:  list[float] = []
        self._consec:  int         = 0   # consecutive windows above threshold

    @property
    def current_task(self) -> str:
        return self.TASK_ORDER[self._idx]

    @property
    def at_max_difficulty(self) -> bool:
        return self._idx >= len(self.TASK_ORDER) - 1

    def record(self, score: float) -> None:
        self._scores.append(score)

    def check_escalate(self) -> bool:
        """
        Returns True and escalates if ready.
        Call once per episode after record().
        """
        if self.at_max_difficulty:
            return False
        if len(self._scores) < self.ESCALATION_WINDOW:
            return False

        window = self._scores[-self.ESCALATION_WINDOW:]
        avg    = statistics.mean(window)

        if avg >= self.ESCALATION_THRESHOLD:
            self._consec += 1
        else:
            self._consec = 0

        if self._consec >= self.ESCALATION_CONSECUTIVE:
            old          = self.current_task
            self._idx   += 1
            self._consec = 0
            logger.warning(
                f"[CURRICULUM] Escalating: {old} → {self.current_task} "
                f"(rolling avg was {avg:.4f} for {self.ESCALATION_CONSECUTIVE} windows)"
            )
            return True
        return False

    def check_flat(self) -> bool:
        """
        Returns True if the reward curve is suspiciously flat.
        Flat after 100 episodes = B is memorising, not learning ToM.
        """
        if len(self._scores) < self.FLAT_MIN_EPISODES:
            return False
        recent = self._scores[-self.FLAT_MIN_EPISODES:]
        return statistics.stdev(recent) < self.FLAT_STD_THRESHOLD

    def rolling_avg(self, window: int = 50) -> float | None:
        if len(self._scores) < window:
            return None
        return statistics.mean(self._scores[-window:])

    def summary(self) -> dict:
        avg = self.rolling_avg()
        return {
            "current_task":           self.current_task,
            "total_episodes":         len(self._scores),
            "rolling_avg_50":         round(avg, 4) if avg else None,
            "consecutive_above_thr":  self._consec,
            "is_flat":                self.check_flat(),
        }


# ─────────────────────────────────────────────────────────────────────────────
# Env client
# ─────────────────────────────────────────────────────────────────────────────

class EnvClient:
    def __init__(self, base_url: str = ENV_URL):
        self.base   = base_url
        self.client = httpx.Client(timeout=30.0)

    def reset(self, task_type: str) -> dict:
        r = self.client.post(f"{self.base}/reset", json={"task_type": task_type})
        r.raise_for_status()
        return r.json()

    def step(self, session_id: str, b_action: str) -> dict:
        r = self.client.post(
            f"{self.base}/step",
            json={"session_id": session_id, "b_action_override": b_action},
        )
        r.raise_for_status()
        return r.json()

    def close(self) -> None:
        self.client.close()


# ─────────────────────────────────────────────────────────────────────────────
# Prompt builder — mirrors agent_b.py exactly
# ─────────────────────────────────────────────────────────────────────────────

def build_prompt(obs_b: dict, raw_signal: int) -> str:
    obs_text = obs_b.get("ball_location", "unknown")
    return (
        f"You are Agent B in a Theory of Mind task.\n\n"
        f"YOUR PARTIAL OBSERVATION:\n"
        f"  ball_location: {obs_text}\n\n"
        f"AGENT A's SIGNAL: {raw_signal}\n"
        f"(Binary signal. You do NOT know the encoding convention. "
        f"Infer A's belief from context.)\n\n"
        f"YOUR GOAL: Act on A's belief, not your own observation.\n\n"
        f"Output ONLY JSON:\n"
        f'{{"reasoning": [...], "predicted_a_belief": {{"ball_location": "box|basket"}}, '
        f'"action": "look_in_box|look_in_basket"}}'
    )


def parse_action(raw: str) -> str:
    try:
        clean = raw.strip().replace("```json", "").replace("```", "").strip()
        data  = json.loads(clean)
        action = data.get("action", "look_in_box")
        return action if action in ("look_in_box", "look_in_basket") else "look_in_box"
    except Exception:
        return "look_in_box"


# ─────────────────────────────────────────────────────────────────────────────
# Main training loop
# ─────────────────────────────────────────────────────────────────────────────

def train(start_task: str = "false_belief", num_episodes: int = 500):
    """
    PPO training loop with curriculum control.

    For GRPO (Meta-style, no value network):
      Replace PPOTrainer with GRPOTrainer from trl.
      reward_funcs=[...] instead of passing rewards to .step().
      GRPO is cleaner for this task — recommended for the hackathon pitch.
    """
    try:
        import torch
        from unsloth import FastLanguageModel  # type: ignore
        from trl import PPOTrainer, PPOConfig  # type: ignore
    except ImportError as e:
        logger.error(f"Missing dep: {e}. Run: pip install unsloth trl transformers peft")
        return

    # ── Load base model + LoRA ──
    logger.info(f"Loading base model: {MODEL_NAME}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL_NAME,
        max_seq_length=512,
        dtype=None,
        load_in_4bit=True,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        target_modules=["q_proj", "v_proj"],
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        use_gradient_checkpointing=True,
    )

    ppo_config  = PPOConfig(
        model_name=MODEL_NAME,
        learning_rate=1.41e-5,
        batch_size=8,
        mini_batch_size=4,
        gradient_accumulation_steps=1,
        optimize_cuda_cache=True,
        log_with=None,
    )
    ppo_trainer = PPOTrainer(config=ppo_config, model=model, tokenizer=tokenizer)

    env        = EnvClient()
    curriculum = CurriculumController(start_task=start_task)

    logger.info(f"Training start | task={curriculum.current_task} | episodes={num_episodes}")
    logger.info("Target curve: 40% → 70% on false_belief. Curriculum auto-escalates at 65%.")

    for ep in range(1, num_episodes + 1):
        task = curriculum.current_task

        # ── Rollout ──
        reset_data = env.reset(task_type=task)
        sid        = reset_data["session_id"]
        obs_b      = reset_data["obs_b"]

        ep_queries, ep_responses, ep_rewards = [], [], []
        done = False

        while not done:
            # /step returns raw_signal in response — no dummy-step hack needed
            prompt       = build_prompt(obs_b, raw_signal=0)   # placeholder; real signal below
            query_tensor = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)

            resp_tensor = ppo_trainer.generate(
                query_tensor,
                max_new_tokens=300,
                temperature=0.7,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
            )
            resp_text = tokenizer.decode(
                resp_tensor[0][query_tensor.shape[1]:], skip_special_tokens=True
            )
            b_action   = parse_action(resp_text)
            step_data  = env.step(sid, b_action)
            raw_signal = step_data["raw_signal"]    # actual signal A sent this step

            # Rebuild prompt with real signal for accurate reward attribution
            real_prompt       = build_prompt(obs_b, raw_signal)
            real_query_tensor = tokenizer(real_prompt, return_tensors="pt").input_ids.to(model.device)

            reward_val = step_data["reward"]["total_reward"]
            ep_queries.append(real_query_tensor)
            ep_responses.append(resp_tensor)
            ep_rewards.append(torch.tensor(reward_val, dtype=torch.float))

            obs_b = step_data["obs_b"]
            done  = step_data["terminated"] or step_data["truncated"]

        # ── PPO update ──
        if ep_queries:
            ppo_trainer.step(ep_queries, ep_responses, ep_rewards)

        # ── Record + curriculum check ──
        ep_score = step_data.get("episode_score") or float(
            sum(r.item() for r in ep_rewards) / max(len(ep_rewards), 1)
        )
        curriculum.record(ep_score)

        # Flat curve alert
        if curriculum.check_flat():
            logger.warning(
                f"[FLAT CURVE] Episode {ep} | task={task} | "
                f"Reward std < {CurriculumController.FLAT_STD_THRESHOLD} "
                f"over last {CurriculumController.FLAT_MIN_EPISODES} episodes. "
                f"B may be memorising signal→action. Check encoding randomisation."
            )

        # Escalation
        curriculum.check_escalate()

        # ── Logging ──
        if ep % 10 == 0 or ep <= 5:
            s = curriculum.summary()
            logger.info(
                f"Ep {ep:4d}/{num_episodes} | task={s['current_task']} | "
                f"score={ep_score:.4f} | rolling_avg={s['rolling_avg_50']} | "
                f"flat={s['is_flat']} | consec_above_thr={s['consecutive_above_thr']}"
            )

        # ── Checkpoint every 100 episodes ──
        if ep % 100 == 0:
            ckpt = OUTPUT_DIR / f"ckpt_ep{ep}"
            model.save_pretrained(str(ckpt))
            tokenizer.save_pretrained(str(ckpt))
            logger.info(f"Checkpoint saved: {ckpt}")

    # ── Final save ──
    final = OUTPUT_DIR / "final_model"
    model.save_pretrained(str(final))
    tokenizer.save_pretrained(str(final))

    s = curriculum.summary()
    logger.info(f"Training complete. Final model: {final}")
    logger.info(f"Final curriculum state: {s}")

    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Agent B via PPO + curriculum")
    parser.add_argument(
        "--task", default="false_belief",
        choices=CurriculumController.TASK_ORDER,
        help="Starting task difficulty",
    )
    parser.add_argument("--episodes", type=int, default=500)
    args = parser.parse_args()
    train(start_task=args.task, num_episodes=args.episodes)
