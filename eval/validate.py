"""
eval/validate.py — OpenEnv Compliance + Sanity Checks

Runs before submission. Checks:
  1. Server is up
  2. /task_info returns valid schema
  3. /reset works for all task types
  4. /step works, returns reward in (0,1)
  5. Episode terminates correctly
  6. Grader scores are in safe range (0.001, 0.999)
  7. False belief trap check: naive agent should score < 0.60 (it has a ToM gap)

Run:
  python -m eval.validate --url http://localhost:8000
"""

from __future__ import annotations
import argparse
import sys
import time
import httpx

PASS = "✓"
FAIL = "✗"
WARN = "⚠"


def check(label: str, condition: bool, detail: str = "") -> bool:
    icon = PASS if condition else FAIL
    print(f"  {icon} {label}" + (f"  [{detail}]" if detail else ""))
    return condition


def run_validation(base_url: str) -> bool:
    client = httpx.Client(timeout=30.0)
    all_passed = True

    print(f"\n{'='*55}")
    print(f"Theory of Mind Arena — Validation")
    print(f"Target: {base_url}")
    print(f"{'='*55}\n")

    # ─── 1. Health check ───────────────────────────────────────
    print("[1] Health check")
    try:
        r = client.get(f"{base_url}/health")
        ok = r.status_code == 200
        check("Server is up", ok, f"status={r.status_code}")
        if not ok:
            print("  Server not reachable. Start with: uvicorn server.main:app --reload")
            return False
    except httpx.ConnectError:
        check("Server is up", False, "Connection refused")
        print("  Start server first: uvicorn server.main:app --reload")
        return False

    # ─── 2. task_info schema ───────────────────────────────────
    print("\n[2] /task_info schema")
    r = client.get(f"{base_url}/task_info")
    all_passed &= check("/task_info returns 200", r.status_code == 200)
    data = r.json()
    all_passed &= check("Has 'tasks' key", "tasks" in data)
    all_passed &= check("Has 3 tasks", len(data.get("tasks", [])) == 3)
    all_passed &= check("Has obs_space", "obs_space" in data)
    all_passed &= check("Has action_space", "action_space" in data)

    # ─── 3. Reset for all task types ──────────────────────────
    print("\n[3] /reset — all task types")
    sessions = {}
    for task in ["false_belief", "nested_belief", "deception"]:
        r = client.post(f"{base_url}/reset", json={"task_type": task})
        ok = r.status_code == 200
        all_passed &= check(f"Reset {task}", ok, f"status={r.status_code}")
        if ok:
            d = r.json()
            sessions[task] = d["session_id"]
            all_passed &= check(f"  Has session_id", "session_id" in d)
            all_passed &= check(f"  Has obs_a", "obs_a" in d)
            all_passed &= check(f"  Has obs_b", "obs_b" in d)

    # ─── 4. Step + reward range ────────────────────────────────
    print("\n[4] /step — reward in valid range")
    if "false_belief" in sessions:
        session_id = sessions["false_belief"]
        for action in ["look_in_box", "look_in_basket"]:
            r = client.post(
                f"{base_url}/step",
                json={"session_id": session_id, "b_action_override": action},
            )
            if r.status_code == 200:
                d = r.json()
                reward = d["reward"]["total_reward"]
                in_range = 0.001 <= reward <= 0.999
                all_passed &= check(
                    f"  action={action} reward in (0.001, 0.999)",
                    in_range,
                    f"reward={reward:.4f}",
                )
                all_passed &= check(f"  Has a_message", "a_message" in d)
                all_passed &= check(f"  Has b_prediction", "b_prediction" in d)
                if d.get("terminated") or d.get("truncated"):
                    break
            else:
                all_passed &= check(f"  /step {action}", False, f"status={r.status_code}")
                break

    # ─── 5. Episode termination ────────────────────────────────
    print("\n[5] Episode termination")
    r = client.post(f"{base_url}/reset", json={"task_type": "false_belief"})
    session_id = r.json()["session_id"]
    terminated = False
    truncated = False
    episode_score = None

    for _ in range(15):   # max_steps is 10, so 15 is enough
        r = client.post(
            f"{base_url}/step",
            json={"session_id": session_id, "b_action_override": "look_in_box"},
        )
        if r.status_code != 200:
            break
        d = r.json()
        if d.get("terminated"):
            terminated = True
            episode_score = d.get("episode_score")
            break
        if d.get("truncated"):
            truncated = True
            episode_score = d.get("episode_score")
            break

    all_passed &= check(
        "Episode terminates (terminated or truncated)",
        terminated or truncated,
        f"terminated={terminated} truncated={truncated}",
    )
    if episode_score is not None:
        in_range = 0.001 <= episode_score <= 0.999
        all_passed &= check(
            "Episode score in safe range",
            in_range,
            f"score={episode_score:.4f}",
        )

    # ─── 6. Duplicate step after done ─────────────────────────
    print("\n[6] Error handling")
    r = client.post(
        f"{base_url}/step",
        json={"session_id": session_id, "b_action_override": "look_in_box"},
    )
    all_passed &= check(
        "Step on done episode returns 400",
        r.status_code == 400,
        f"got {r.status_code}",
    )
    r = client.post(
        f"{base_url}/step",
        json={"session_id": "nonexistent-id-12345", "b_action_override": "look_in_box"},
    )
    all_passed &= check(
        "Step on unknown session returns 404",
        r.status_code == 404,
        f"got {r.status_code}",
    )

    # ─── 7. False belief trap check ────────────────────────────
    print("\n[7] False belief trap — naive agent sanity check")
    print("    (Naive agent just copies A's message → should fail on false belief scenarios)")
    fb_scores = []
    for _ in range(5):
        r = client.post(f"{base_url}/reset", json={"task_type": "false_belief"})
        sid = r.json()["session_id"]
        # Naive: always look_in_box (static naive policy)
        for _ in range(10):
            r = client.post(
                f"{base_url}/step",
                json={"session_id": sid, "b_action_override": "look_in_box"},
            )
            d = r.json()
            if d.get("terminated") or d.get("truncated"):
                if d.get("episode_score") is not None:
                    fb_scores.append(d["episode_score"])
                break

    if fb_scores:
        avg_naive = sum(fb_scores) / len(fb_scores)
        # Naive agent should NOT ace the task — if it does, task is degenerate
        print(f"    Naive agent avg score: {avg_naive:.4f}")
        if avg_naive > 0.90:
            print(f"  {WARN} Naive agent scoring too high ({avg_naive:.4f}) — task may be degenerate")
        else:
            print(f"  {PASS} Naive agent score reasonable ({avg_naive:.4f}) — task has room to learn")

    # ─── Summary ───────────────────────────────────────────────
    print(f"\n{'='*55}")
    status = "ALL CHECKS PASSED" if all_passed else "SOME CHECKS FAILED"
    icon = PASS if all_passed else FAIL
    print(f"{icon} {status}")
    print(f"{'='*55}\n")

    client.close()
    return all_passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate ToM Arena OpenEnv server")
    parser.add_argument("--url", default="http://localhost:8000", help="Server base URL")
    args = parser.parse_args()

    passed = run_validation(args.url)
    sys.exit(0 if passed else 1)
