"""
server/agents/agent_a.py — Fixed Rule-Based Agent A

A is NOT trained in V1. Accepts the episode encoding key and uses it
to encode its belief into a raw binary signal.

Not trainable in V1. Two-agent joint training = unstable. Fix A, train B only.
"""

from __future__ import annotations
from server.world import WorldState, EpisodeEncoding, get_a_true_belief, encode_message


class AgentA:
    """
    Deterministic rule: honestly report your belief using this episode's encoding key.

    The encoding key is per-episode random. A uses it; B never sees it.
    B must infer what A's signal means — that inference IS the ToM task.
    """

    def act(self, world: WorldState, encoding: EpisodeEncoding) -> int:
        """Returns raw binary signal: 0 or 1. Meaning depends on episode encoding key."""
        belief = get_a_true_belief(world)
        return encode_message(belief, encoding)

    def __repr__(self) -> str:
        return "AgentA(policy=honest_rule_based, trainable=False)"
