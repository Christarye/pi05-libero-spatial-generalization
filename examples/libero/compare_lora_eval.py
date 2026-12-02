import json
import math
from pathlib import Path
from collections import defaultdict
from statistics import mean

ROOT = Path("data/libero/traces")

MODELS = {
    "Baseline": ROOT / "baseline_dev_02",
    "Expert-LoRA": ROOT / "expert_smoke_dev_02",
}

BOWL = "akita_black_bowl_1"
PLATE = "plate_1"
RAMEKIN = "glazed_rim_porcelain_ramekin_1"

def dist(a, b):
    return math.hypot(
        a[0] - b[0],
        a[1] - b[1],
    ) * 100

results = {}
summaries = {}

for model, root in MODELS.items():

    rows = {}
    groups = defaultdict(list)

    for p in sorted(root.glob("*_trace.json")):

        t = json.loads(p.read_text())

        initial = t["initial"]["objects"]
        final = t["final"]["objects"]

        goal = dist(final[BOWL], final[PLATE])
        ramekin = dist(final[BOWL], final[RAMEKIN])

        lift = max(
            s["after"]["objects"][BOWL][2]
            - initial[BOWL][2]
            for s in t["steps"]
        ) * 100

        key = (
            t["group"],
            t["task_id"],
            t["episode_id"],
        )

        assert key not in rows, key

        row = {
            "success": int(t["success"]),
            "goal": goal,
            "ramekin": ramekin,
            "bias": goal - ramekin,
            "lift": lift,
        }

        rows[key] = row

        groups[key[:2]].append(row)

    assert len(rows) == 12, (model, len(rows))

    results[model] = rows

    summaries[model] = groups

assert (
    results["Baseline"].keys()
    == results["Expert-LoRA"].keys()
)

print("===== MODEL COMPARISON =====")

for model, groups in summaries.items():

    print("\nMODEL:", model)

    for (group, tid), rows in sorted(groups.items()):

        n = len(rows)
        k = sum(r["success"] for r in rows)

        print(
            group,
            "Task", tid,
            f"SR={k}/{n}",
            f"Goal={mean(r['goal'] for r in rows):.2f}cm",
            f"Bias={mean(r['bias'] for r in rows):.2f}cm",
            f"Lift={mean(r['lift'] for r in rows):.2f}cm",
        )

print("\n===== MATCHED SCENE COMPARISON =====")

for key in sorted(results["Baseline"]):

    b = results["Baseline"][key]
    l = results["Expert-LoRA"][key]

    print(
        key,
        "Success:",
        b["success"], "->", l["success"],
        f"Goal: {b['goal']:.2f} -> {l['goal']:.2f}cm",
        f"Bias: {b['bias']:.2f} -> {l['bias']:.2f}cm",
    )

print("\n[PASS] Matched evaluation scenes")
