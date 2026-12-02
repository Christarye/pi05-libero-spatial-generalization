import csv
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path("data/libero/evaluation/m20_unseen_v1")

MODELS = [
    "M0_baseline",
    "M1_standard",
    "M2_counterfactual",
]

plan = json.loads(
    (ROOT / "unseen_plan.json").read_text()
)

expected = {
    (
        r["position_id"],
        r["task_id"],
        r["episode_id"],
    )
    for r in plan["cases"]
}

assert len(expected) == 30

rows = []

for model in MODELS:

    files = sorted(
        (ROOT / model).glob("*_trace.json")
    )

    assert len(files) == 30, (model, len(files))

    seen = set()

    for p in files:

        t = json.loads(p.read_text())

        key = (
            t["position_id"],
            t["task_id"],
            t["episode_id"],
        )

        assert key not in seen
        seen.add(key)

        assert t["model"] == model
        assert t["max_steps"] == 220
        assert t["replan_steps"] == 5

        assert len(t["states"]) == t["num_steps"] + 1
        assert len(t["actions"]) == t["num_steps"]

        case = next(
            r for r in plan["cases"]
            if (
                r["position_id"],
                r["task_id"],
                r["episode_id"],
            ) == key
        )

        assert t["target_xy"] == case["target_xy"]

        rows.append({
            "model": model,
            "position_id": key[0],
            "task_id": key[1],
            "episode_id": key[2],
            **t["metrics"],
        })

    assert seen == expected

assert len(rows) == 90


def avg(data, key):

    v = [
        r[key] for r in data
        if r[key] is not None
    ]

    return mean(v) if v else None


def fmt(x):
    return f"{x:.2f}" if x is not None else "N/A"


def wilson(k, n):

    z = 1.96
    p = k / n

    den = 1 + z*z/n

    center = (p + z*z/(2*n)) / den

    half = z * math.sqrt(
        p*(1-p)/n + z*z/(4*n*n)
    ) / den

    return [
        round(100 * max(0, center-half), 2),
        round(100 * min(1, center+half), 2),
    ]


def summarize(data):

    n = len(data)
    s = sum(r["success"] for r in data)

    grasped = [
        r for r in data if r["grasp_success"]
    ]

    return {
        "n": n,
        "successes": s,
        "sr_pct": 100*s/n,
        "ci95": wilson(s, n),
        "gsr_pct": 100*len(grasped)/n,
        "cpsr_pct": (
            100 * mean(r["success"] for r in grasped)
            if grasped else None
        ),
        "goal_cm": avg(data, "goal_distance_cm"),
        "grasped_goal_cm": avg(
            grasped, "goal_distance_cm"
        ),
        "direction": avg(data, "direction_alignment"),
        "success_steps": avg(data, "steps_to_success"),
    }


results = []

for model in MODELS:

    print("\n=====", model, "=====")

    data = [
        r for r in rows if r["model"] == model
    ]

    subsets = [("overall", data)]

    for tid in [7, 9]:

        subsets.append((
            f"task_{tid}",
            [r for r in data if r["task_id"] == tid],
        ))

    for pid in [1, 2, 3]:

        subsets.append((
            f"position_{pid}",
            [r for r in data if r["position_id"] == pid],
        ))

        for tid in [7, 9]:

            subsets.append((
                f"position_{pid}_task_{tid}",
                [
                    r for r in data
                    if r["position_id"] == pid
                    and r["task_id"] == tid
                ],
            ))

    for name, subset in subsets:

        a = summarize(subset)

        results.append({
            "model": model,
            "subset": name,
            **a,
        })

        print(
            name,
            f'{a["successes"]}/{a["n"]}',
            "SR=", fmt(a["sr_pct"]),
            "GSR=", fmt(a["gsr_pct"]),
            "CPSR=", fmt(a["cpsr_pct"]),
            "GD=", fmt(a["goal_cm"]),
            "Direction=", fmt(a["direction"]),
            "95%CI=", a["ci95"],
        )


overall = {
    r["model"]: r
    for r in results
    if r["subset"] == "overall"
}

gain = (
    overall["M2_counterfactual"]["sr_pct"]
    - overall["M1_standard"]["sr_pct"]
)

improvement = (
    overall["M2_counterfactual"]["sr_pct"]
    - overall["M0_baseline"]["sr_pct"]
)

print("\n===== GENERALIZATION GAIN =====")
print("Counterfactual Gain:", gain, "pp")
print("Improvement vs Baseline:", improvement, "pp")


lookup = {
    (
        r["model"],
        r["position_id"],
        r["task_id"],
        r["episode_id"],
    ): r
    for r in rows
}

print("\n===== MATCHED CASE COMPARISON =====")

for ref in MODELS[:2]:

    better = worse = 0
    goal_changes = []

    for key in sorted(expected):

        a = lookup[(ref, *key)]
        b = lookup[("M2_counterfactual", *key)]

        better += b["success"] > a["success"]
        worse += b["success"] < a["success"]

        goal_changes.append(
            b["goal_distance_cm"]
            - a["goal_distance_cm"]
        )

    print(
        "M2 vs", ref,
        "better=", better,
        "worse=", worse,
        "same=", 30-better-worse,
        "delta_goal_cm=", fmt(mean(goal_changes)),
    )


with (ROOT / "per_episode_metrics.csv").open(
    "w", newline=""
) as f:

    writer = csv.DictWriter(
        f, fieldnames=list(rows[0])
    )

    writer.writeheader()
    writer.writerows(rows)

(ROOT / "unseen_summary.json").write_text(
    json.dumps({
        "results": results,
        "counterfactual_gain_pp": gain,
        "improvement_vs_baseline_pp": improvement,
    }, indent=2)
)

print("\n[PASS] 90 unseen rollouts verified")
