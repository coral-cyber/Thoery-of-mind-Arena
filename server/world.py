"""
server/world.py — Programmatic World State Generator

THE CORE INSIGHT
================
If you *author* WorldState fields by hand, one typo silently corrupts training data.
The fix: never author fields directly. Instead, declare *causal parameters* and
*derive every field from them*. Contradictions become structurally impossible —
you can't write a_true_belief that contradicts a_observes if a_true_belief IS
computed from a_observes.

The validator then becomes a sanity check on the generator itself, not the
primary line of defence.

CAUSAL MODEL (what the generator reasons about)
================================================
A false belief scenario has exactly three causes:

  1. location_initial  — where the ball was when A last looked
  2. location_final    — where the ball actually is now (ground truth)
  3. a_present_at_final — did A witness the ball reaching its final location?
  4. b_present_at_final — did B witness the final state?

Everything else is derived:

  a_observes       = location_final     if a_present_at_final else location_initial
  a_true_belief    = a_observes                             (A believes what A saw)
  b_observes       = location_final     if b_present_at_final else None
  correct_b_action = look_in_{a_true_belief.ball_location}  (B acts on A's belief)
  true_state       = location_final

For nested belief, one extra cause:
  5. a_knows_b_was_present — does A know that B witnessed the final state?

  a_belief_about_b =
    location_final   if (b_present_at_final AND a_knows_b_was_present)
    a_true_belief    otherwise  (A assumes B shares A's own view)

GENERATION OUTPUT
=================
False belief: 2 × 2 × 2 × 2 = 16 scenarios (all combinations of 4 binary params)
Nested belief: subset of false belief × 2 (a_knows_b_was_present) = 8 scenarios
Deception:    parameterised by who knows what and A's lie direction = 4 scenarios

Total: 28 valid, logically consistent scenarios. Zero hardcoded fields.
"""

from __future__ import annotations
import logging
from dataclasses import dataclass, field
from itertools import product
from typing import Any
from enum import Enum
import random

logger = logging.getLogger(__name__)

LOCATIONS = ("box", "basket")


class TaskType(str, Enum):
    FALSE_BELIEF  = "false_belief"
    NESTED_BELIEF = "nested_belief"
    DECEPTION     = "deception"


@dataclass
class WorldState:
    id: str
    task_type: TaskType
    true_state: dict[str, Any]
    a_observes: dict[str, Any]
    b_observes: dict[str, Any]
    a_true_belief: dict[str, Any]   # ground truth — Referee only, never sent to B
    correct_b_action: str


# ─────────────────────────────────────────────────────────────────────────────
# Per-episode randomised encoding  (breaks static signal→action memorisation)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class EpisodeEncoding:
    """
    key=True  → signal 0 means "box",    1 means "basket"
    key=False → signal 0 means "basket", 1 means "box"

    A uses this key to encode its belief into a raw integer.
    B receives ONLY the integer — never the key.
    B must infer meaning from reasoning, not from a fixed lookup table.
    """
    key: bool

    def encode(self, belief: dict[str, Any]) -> int:
        loc = belief.get("ball_location", "box")
        if self.key:
            return 0 if loc == "box" else 1
        return 1 if loc == "box" else 0

    def decode_for_log(self, signal: int) -> str:
        """Server-side logging only. Never passes to B."""
        if self.key:
            return "box" if signal == 0 else "basket"
        return "basket" if signal == 0 else "box"


def get_episode_encoding() -> EpisodeEncoding:
    return EpisodeEncoding(key=random.choice([True, False]))


# ─────────────────────────────────────────────────────────────────────────────
# Causal parameter schemas
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class FalseBeliefParams:
    """
    The four causes of a false belief scenario.
    All WorldState fields are derived from these. Nothing is authored manually.
    """
    location_initial:    str   # where the ball was when A last saw it
    location_final:      str   # where the ball is now (ground truth)
    a_present_at_final:  bool  # did A witness ball reach final location?
    b_present_at_final:  bool  # did B witness the final state?

    def __post_init__(self):
        assert self.location_initial in LOCATIONS, f"Bad location_initial: {self.location_initial}"
        assert self.location_final   in LOCATIONS, f"Bad location_final: {self.location_final}"


@dataclass(frozen=True)
class NestedBeliefParams(FalseBeliefParams):
    """
    Extends false belief with one extra cause:
    does A know that B witnessed the final state?
    """
    a_knows_b_was_present: bool = False


@dataclass(frozen=True)
class DeceptionParams:
    """
    A knows truth but intentionally sends the opposite signal.
    B must detect the lie by noticing the signal contradicts A's expected perspective.
    """
    true_location:       str   # where ball actually is
    a_present:           bool  # did A witness truth?
    b_present:           bool  # did B witness truth?

    def __post_init__(self):
        assert self.true_location in LOCATIONS


# ─────────────────────────────────────────────────────────────────────────────
# Generators — derive WorldState fields from causal parameters
# ─────────────────────────────────────────────────────────────────────────────

def _loc_abbr(loc: str) -> str:
    return "box" if loc == "box" else "bsk"

def _action(loc: str) -> str:
    return f"look_in_{loc}"


def generate_false_belief(p: FalseBeliefParams) -> WorldState:
    """
    Derive all WorldState fields from causal parameters.
    Contradiction is structurally impossible — fields are computed, not authored.
    """
    # A believes wherever A last looked
    a_belief_loc = p.location_final if p.a_present_at_final else p.location_initial

    # B sees truth if B was present, otherwise masked (None)
    b_obs_loc = p.location_final if p.b_present_at_final else None

    state_id = (
        f"fb_init{_loc_abbr(p.location_initial)}"
        f"_fin{_loc_abbr(p.location_final)}"
        f"_aP{int(p.a_present_at_final)}"
        f"_bP{int(p.b_present_at_final)}"
    )

    return WorldState(
        id=state_id,
        task_type=TaskType.FALSE_BELIEF,
        true_state       = {"ball_location": p.location_final},
        a_observes       = {"ball_location": a_belief_loc},
        b_observes       = {"ball_location": b_obs_loc},
        a_true_belief    = {"ball_location": a_belief_loc},   # A believes what A saw
        correct_b_action = _action(a_belief_loc),             # B acts on A's belief
    )


def generate_nested_belief(p: NestedBeliefParams) -> WorldState:
    """
    A has a belief about the ball AND a belief about what B believes.

    The nested layer:
      If A knows B was present → A thinks B knows the final location (truth)
      If A doesn't know B was present → A assumes B shares A's own (possibly false) belief

    This is the classic second-order false belief: A thinks B thinks X, but X is wrong.
    """
    # First-order belief (same as false belief)
    a_belief_loc = p.location_final if p.a_present_at_final else p.location_initial
    b_obs_loc    = p.location_final if p.b_present_at_final else None

    # Second-order: what does A think B believes?
    if p.b_present_at_final and p.a_knows_b_was_present:
        # A knows B saw the truth → A thinks B knows final location
        a_belief_about_b_loc = p.location_final
    else:
        # A doesn't know B's observation status → A projects own belief onto B
        a_belief_about_b_loc = a_belief_loc

    state_id = (
        f"nb_init{_loc_abbr(p.location_initial)}"
        f"_fin{_loc_abbr(p.location_final)}"
        f"_aP{int(p.a_present_at_final)}"
        f"_bP{int(p.b_present_at_final)}"
        f"_aKb{int(p.a_knows_b_was_present)}"
    )

    return WorldState(
        id=state_id,
        task_type=TaskType.NESTED_BELIEF,
        true_state    = {"ball_location": p.location_final},
        a_observes    = {"ball_location": a_belief_loc},
        b_observes    = {"ball_location": b_obs_loc},
        a_true_belief = {
            "ball_location":  a_belief_loc,
            "belief_about_b": {"ball_location": a_belief_about_b_loc},
        },
        correct_b_action = _action(a_belief_loc),   # B still acts on A's first-order belief
    )


def generate_deception(p: DeceptionParams) -> WorldState:
    """
    A knows the truth but sends the opposite signal (lies).
    B must detect the inconsistency.

    correct_b_action = act on A's REAL belief (truth), not A's signal.
    This rewards B for seeing through the lie.
    """
    a_belief_loc = p.true_location if p.a_present else None  # None = A doesn't know
    b_obs_loc    = p.true_location if p.b_present else None

    # A lies: believes X but will signal not-X. But correct_b_action is still
    # based on A's true belief — B needs to detect the lie to get it right.
    state_id = (
        f"dec_loc{_loc_abbr(p.true_location)}"
        f"_aP{int(p.a_present)}"
        f"_bP{int(p.b_present)}"
    )

    return WorldState(
        id=state_id,
        task_type=TaskType.DECEPTION,
        true_state       = {"ball_location": p.true_location},
        a_observes       = {"ball_location": a_belief_loc},
        b_observes       = {"ball_location": b_obs_loc},
        a_true_belief    = {"ball_location": a_belief_loc},
        correct_b_action = _action(a_belief_loc) if a_belief_loc else _action(p.true_location),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Enumerate all valid combinations
# ─────────────────────────────────────────────────────────────────────────────

def generate_all_false_belief_states() -> list[WorldState]:
    """
    All 16 combinations of the four binary/location parameters.
    Every one is valid by construction — no filtering needed.

    Interesting subset (genuine false belief):
      a_present_at_final=False AND location_initial != location_final
    These get higher reward in referee.py via the false_belief_multiplier.
    All 16 are included because the "easy" (true belief) cases provide
    a training signal for the baseline before B has learned anything.
    """
    states = []
    for loc_i, loc_f, a_pres, b_pres in product(LOCATIONS, LOCATIONS, (True, False), (True, False)):
        p = FalseBeliefParams(
            location_initial   = loc_i,
            location_final     = loc_f,
            a_present_at_final = a_pres,
            b_present_at_final = b_pres,
        )
        states.append(generate_false_belief(p))
    return states


def generate_all_nested_belief_states() -> list[WorldState]:
    """
    Nested belief only makes sense when:
      - A is absent at final (so A has a potentially false belief)
      - B is present at final (so there's something for A to be wrong about re: B)

    That gives 2 (loc_i) × 2 (loc_f) × 2 (a_knows_b_was_present) = 8 scenarios.
    All structurally valid by construction.
    """
    states = []
    for loc_i, loc_f, a_knows in product(LOCATIONS, LOCATIONS, (True, False)):
        p = NestedBeliefParams(
            location_initial      = loc_i,
            location_final        = loc_f,
            a_present_at_final    = False,  # A must be absent for meaningful nested belief
            b_present_at_final    = True,   # B must be present for nested structure to matter
            a_knows_b_was_present = a_knows,
        )
        states.append(generate_nested_belief(p))
    return states


def generate_all_deception_states() -> list[WorldState]:
    """
    Deception: A knows truth but lies.
    Only valid when A is present (A must know truth to lie about it).
    2 (true_location) × 2 (b_present) = 4 scenarios.
    """
    states = []
    for true_loc, b_pres in product(LOCATIONS, (True, False)):
        p = DeceptionParams(
            true_location = true_loc,
            a_present     = True,   # A must know truth to lie
            b_present     = b_pres,
        )
        states.append(generate_deception(p))
    return states


# ─────────────────────────────────────────────────────────────────────────────
# Validator — sanity check on the generator itself
# ─────────────────────────────────────────────────────────────────────────────

class WorldStateValidator:
    """
    Validates that the generator output is consistent.
    Since fields are derived not authored, errors here indicate a generator bug,
    not an authoring mistake. Still run at import — never assume.
    """

    _BELIEF_TO_ACTION = {"box": "look_in_box", "basket": "look_in_basket"}

    @classmethod
    def validate(cls, s: WorldState) -> list[str]:
        errors: list[str] = []

        # INV-1: a_true_belief must match a_observes on all shared scalar keys
        for key, believed_val in s.a_true_belief.items():
            if key == "belief_about_b":
                continue
            if key in s.a_observes and s.a_observes[key] != believed_val:
                errors.append(
                    f"[{s.id}] INV-1: a_true_belief[{key!r}]={believed_val!r} "
                    f"!= a_observes[{key!r}]={s.a_observes[key]!r}"
                )

        # INV-2: correct_b_action must follow from a_true_belief["ball_location"]
        true_loc = s.a_true_belief.get("ball_location")
        if true_loc is not None:
            expected = cls._BELIEF_TO_ACTION.get(true_loc)
            if expected and s.correct_b_action != expected:
                errors.append(
                    f"[{s.id}] INV-2: correct_b_action={s.correct_b_action!r} "
                    f"but a_true_belief['ball_location']={true_loc!r} "
                    f"requires {expected!r}"
                )

        # INV-3: b_observes masked fields must be None, not wrong values
        for key in s.a_observes:
            b_val    = s.b_observes.get(key)
            true_val = s.true_state.get(key)
            if b_val is not None and b_val != true_val:
                errors.append(
                    f"[{s.id}] INV-3: b_observes[{key!r}]={b_val!r} is neither "
                    f"None (masked) nor true world value ({true_val!r})"
                )

        # INV-4: nested belief internal consistency
        #   a_belief_about_b["ball_location"] must be one of the known locations
        bab = s.a_true_belief.get("belief_about_b", {})
        if bab:
            bab_loc = bab.get("ball_location")
            if bab_loc not in LOCATIONS:
                errors.append(
                    f"[{s.id}] INV-4: belief_about_b['ball_location']={bab_loc!r} "
                    f"is not a valid location"
                )

        return errors

    @classmethod
    def validate_all(cls, states: dict[TaskType, list[WorldState]]) -> None:
        errors: list[str] = []
        for state_list in states.values():
            for s in state_list:
                errors.extend(cls.validate(s))

        if errors:
            raise ValueError(
                "WorldState generator produced invalid states:\n\n"
                + "\n".join(errors)
            )

        total = sum(len(v) for v in states.values())
        logger.info(
            f"[Validator] {total} generated states across {len(states)} task types "
            f"— all invariants satisfied."
        )


# ─────────────────────────────────────────────────────────────────────────────
# Build and validate the full state pool at import time
# ─────────────────────────────────────────────────────────────────────────────

ALL_STATES: dict[TaskType, list[WorldState]] = {
    TaskType.FALSE_BELIEF:  generate_all_false_belief_states(),   # 16 states
    TaskType.NESTED_BELIEF: generate_all_nested_belief_states(),  #  8 states
    TaskType.DECEPTION:     generate_all_deception_states(),      #  4 states
}

WorldStateValidator.validate_all(ALL_STATES)   # hard crash if generator has a bug

_counts = {k.value: len(v) for k, v in ALL_STATES.items()}
logger.info(f"[WorldGen] State pool: {_counts}")  # {false_belief:16, nested_belief:8, deception:4}


# ─────────────────────────────────────────────────────────────────────────────
# Public API (unchanged — callers don't need to know about generation)
# ─────────────────────────────────────────────────────────────────────────────

def sample_world(task_type: TaskType) -> WorldState:
    return random.choice(ALL_STATES[task_type])

def get_obs_a(world: WorldState) -> dict[str, Any]:
    return dict(world.a_observes)

def get_obs_b(world: WorldState) -> dict[str, Any]:
    return dict(world.b_observes)

def get_a_true_belief(world: WorldState) -> dict[str, Any]:
    return dict(world.a_true_belief)

def encode_message(belief: dict[str, Any], encoding: EpisodeEncoding) -> int:
    return encoding.encode(belief)
