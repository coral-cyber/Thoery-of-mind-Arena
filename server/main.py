"""
server/main.py — FastAPI OpenEnv Server

Key change from V1: EpisodeEncoding is generated at /reset and stored in session.
A uses it to encode. B receives only the raw signal — key is never sent to B.
"""

from __future__ import annotations
import logging
import uuid
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from server.world import (
    WorldState, TaskType, EpisodeEncoding,
    sample_world, get_obs_a, get_obs_b, get_a_true_belief, get_episode_encoding,
)
from server.agents.agent_a import AgentA
from server.agents.agent_b import AgentB
from server.referee import compute_reward
from server.graders import false_belief, nested_belief, deception

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── In-memory session store ──────────────────────────────────────────────────
# session_id → { world, encoding, step_count, episode_log, done, task_type }
SESSIONS: dict[str, dict] = {}

GRADERS = {
    TaskType.FALSE_BELIEF:  false_belief.grade,
    TaskType.NESTED_BELIEF: nested_belief.grade,
    TaskType.DECEPTION:     deception.grade,
}

MAX_STEPS = {
    TaskType.FALSE_BELIEF:  10,
    TaskType.NESTED_BELIEF: 15,
    TaskType.DECEPTION:     20,
}


# ── Lifespan: load agents once at startup ────────────────────────────────────
agent_a: AgentA
agent_b: AgentB


@asynccontextmanager
async def lifespan(app: FastAPI):
    global agent_a, agent_b
    logger.info("Loading agents...")
    agent_a = AgentA()
    agent_b = AgentB()
    logger.info(f"  {agent_a}")
    logger.info(f"  {agent_b}")
    yield
    logger.info("Shutdown.")


app = FastAPI(
    title="Theory of Mind Arena",
    description="OpenEnv — multi-agent RL environment for ToM tasks",
    version="1.1.0",
    lifespan=lifespan,
)


# ── Schemas ──────────────────────────────────────────────────────────────────

class ResetRequest(BaseModel):
    task_type: str  = Field(default="false_belief")
    session_id: str | None = Field(default=None)


class ResetResponse(BaseModel):
    session_id: str
    task_type: str
    obs_a: dict[str, Any]
    obs_b: dict[str, Any]
    world_id: str
    max_steps: int
    # NOTE: encoding key is NOT in this response. B must infer from signal.


class StepRequest(BaseModel):
    session_id: str
    b_action_override: str | None = Field(
        default=None,
        description=(
            "Inject B's action externally (for RL training loop). "
            "If None, env runs AgentB internally using the loaded model."
        ),
    )


class StepResponse(BaseModel):
    session_id: str
    step: int
    raw_signal: int                  # what A sent (0 or 1) — encoding key unknown to B
    b_prediction: dict[str, Any]
    reward: dict[str, Any]
    obs_a: dict[str, Any]
    obs_b: dict[str, Any]
    terminated: bool
    truncated: bool
    episode_score: float | None
    info: dict[str, Any]


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.post("/reset", response_model=ResetResponse)
async def reset(req: ResetRequest = ResetRequest()):
    try:
        task_type = TaskType(req.task_type)
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown task_type '{req.task_type}'. "
                   f"Valid: {[t.value for t in TaskType]}"
        )

    world    = sample_world(task_type)
    encoding = get_episode_encoding()           # random key, stored server-side only
    sid      = req.session_id or str(uuid.uuid4())

    SESSIONS[sid] = {
        "world":       world,
        "encoding":    encoding,               # never sent to B
        "step_count":  0,
        "episode_log": [],
        "done":        False,
        "task_type":   task_type,
    }

    logger.info(
        f"[RESET] sid={sid} task={task_type.value} world={world.id} "
        f"encoding_key={encoding.key}"
    )

    return ResetResponse(
        session_id=sid,
        task_type=task_type.value,
        obs_a=get_obs_a(world),
        obs_b=get_obs_b(world),
        world_id=world.id,
        max_steps=MAX_STEPS[task_type],
    )


@app.post("/step", response_model=StepResponse)
async def step(req: StepRequest):
    session = SESSIONS.get(req.session_id)
    if session is None:
        raise HTTPException(
            status_code=404,
            detail=f"Session '{req.session_id}' not found. Call /reset first."
        )
    if session["done"]:
        raise HTTPException(status_code=400, detail="Episode done. Call /reset.")

    world:     WorldState     = session["world"]
    encoding:  EpisodeEncoding = session["encoding"]
    task_type: TaskType       = session["task_type"]
    step_num                  = session["step_count"] + 1

    # ── Step 1: A encodes its belief using episode key ──
    raw_signal = agent_a.act(world, encoding)

    # ── Step 2: B receives (obs_b, raw_signal) — key not provided ──
    obs_b = get_obs_b(world)

    if req.b_action_override is not None:
        # External RL loop injecting B's action
        from server.agents.agent_b import BeliefPrediction
        override_loc = "box" if req.b_action_override == "look_in_box" else "basket"
        b_pred = BeliefPrediction(
            predicted_belief={"ball_location": override_loc},
            action=req.b_action_override,
            reasoning_steps=[],
            raw_output="[OVERRIDE]",
        )
    else:
        b_pred = agent_b.act(obs_b, raw_signal)

    # ── Step 3: Referee scores ──
    reward_info = compute_reward(b_pred, world)

    # ── Step 4: Termination ──
    session["episode_log"].append(reward_info)
    session["step_count"] = step_num

    terminated = reward_info["is_correct"]
    truncated  = step_num >= MAX_STEPS[task_type]

    episode_score = None
    if terminated or truncated:
        session["done"] = True
        episode_score   = GRADERS[task_type](session["episode_log"])
        logger.info(
            f"[END] sid={req.session_id} steps={step_num} "
            f"score={episode_score:.4f} terminated={terminated} truncated={truncated}"
        )

    logger.info(
        f"[STEP {step_num}] sid={req.session_id} "
        f"signal={raw_signal}({encoding.decode_for_log(raw_signal)}) "
        f"action={b_pred.action} reward={reward_info['total_reward']:.4f} "
        f"correct={reward_info['is_correct']}"
    )

    return StepResponse(
        session_id=req.session_id,
        step=step_num,
        raw_signal=raw_signal,
        b_prediction={
            "predicted_belief": b_pred.predicted_belief,
            "action":           b_pred.action,
            "reasoning_steps":  b_pred.reasoning_steps,
        },
        reward=reward_info,
        obs_a=get_obs_a(world),
        obs_b=obs_b,
        terminated=terminated,
        truncated=truncated,
        episode_score=episode_score,
        info={"world_id": world.id, "task_type": task_type.value},
    )


@app.get("/task_info")
async def task_info():
    return {
        "tasks": [
            {
                "id":                t.value,
                "max_steps":         MAX_STEPS[t],
                "reward_threshold":  {
                    TaskType.FALSE_BELIEF:  0.65,
                    TaskType.NESTED_BELIEF: 0.60,
                    TaskType.DECEPTION:     0.55,
                }[t],
            }
            for t in TaskType
        ],
        "obs_space": {
            "agent_a": ["ball_location"],
            "agent_b": ["ball_location"],  # ball_location masked to None in many states
        },
        "action_space": {
            "agent_a": [0, 1],
            "agent_b": ["look_in_box", "look_in_basket"],
        },
        "encoding": "per-episode random — B does not receive encoding key",
    }


@app.post("/render")
async def render(session_id: str | None = None):
    if session_id is None:
        return {"active_sessions": list(SESSIONS.keys())}

    session = SESSIONS.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")

    world:    WorldState     = session["world"]
    encoding: EpisodeEncoding = session["encoding"]
    return {
        "session_id":    session_id,
        "world_id":      world.id,
        "task_type":     session["task_type"].value,
        "step_count":    session["step_count"],
        "done":          session["done"],
        "true_state":    world.true_state,
        "a_observes":    world.a_observes,
        "b_observes":    world.b_observes,
        "a_true_belief": world.a_true_belief,
        "correct_b_action": world.correct_b_action,
        # Server-side debug — shows encoding convention for this episode
        "encoding_key":  encoding.key,
        "encoding_legend": {
            "0": encoding.decode_for_log(0),
            "1": encoding.decode_for_log(1),
        },
        "episode_log": [
            {"step": i + 1, "reward": s["total_reward"], "correct": s["is_correct"]}
            for i, s in enumerate(session["episode_log"])
        ],
    }


@app.get("/health")
async def health():
    return {"status": "ok", "active_sessions": len(SESSIONS)}
