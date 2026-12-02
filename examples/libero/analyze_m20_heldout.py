import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path(
    "data/libero/evaluation/m20_heldout_v1"
)

MODELS = [
    "M0_baseline",
    "M1_standard",
    "M2_counterfactual",
]

traces = {}
rows = []

for model in MODELS:

    files = sorted(
        (ROOT / model).glob("*_trace.json")
    )

    assert len(files) == 120, (
        model,
        "Expected 120 traces",
        "Found", len(files),
    )

    seen = set()

    for p in files:

        t = json.loads(p.read_text())

        assert t["model"] == model

        key = (
            t["group"],
            t["task_id"],
            t["episode_id"],
        )

        assert key not in seen
        seen.add(key)

        assert t["max_steps"] == 220
        assert t["replan_steps"] == 5

        assert len(t["states"]) == (
            t["num_steps"] + 1
        )

        assert len(t["actions"]) == t["num_steps"]

        traces[(model, *key)] = t

        rows.append({
            "model": model,
            "group": t["group"],
            "task_id": t["task_id"],
            "episode_id": t["episode_id"],
            **t["metrics"],
        })

    expected = {
        (g, tid, ep)
        for g in ["standard", "swap"]
        for tid in [7, 9]
        for ep in range(20, 50)
    }

    assert seen == expected

assert len(rows) == 360


def avg(data, key):

    values = [
        r[key] for r in data
        if r[key] is not None
    ]

    return (
        mean(values)
        if values else None
    )


def percent(a, b):

    return 100 * a / b if b else None


def wilson(k, n):

    if n == 0:
        return None, None

    z = 1.96
    p = k / n

    den = 1 + z*z/n

    center = (
        p + z*z/(2*n)
    ) / den

    half = z * math.sqrt(
        p*(1-p)/n
        + z*z/(4*n*n)
    ) / den

    return (
        100 * max(0, center-half),
        100 * min(1, center+half),
    )


def aggregate(data):

    n = len(data)

    s = sum(
        r["success"] for r in data
    )

    grasped = [
        r for r in data
        if r["grasp_success"]
    ]

    g = len(grasped)

    gs = sum(
        r["success"] for r in grasped
    )

    low, high = wilson(s, n)

    return {
        "n": n,
        "successes": s,
        "sr_pct": percent(s, n),

        "sr_ci95_low": low,
        "sr_ci95_high": high,

        "grasps": g,
        "grasp_sr_pct": percent(g, n),

        "conditional_placement_pct":
            percent(gs, g),

        "goal_cm":
            avg(data, "goal_distance_cm"),

        "goal_after_grasp_cm":
            avg(grasped, "goal_distance_cm"),

        "prior_cm":
            avg(data, "prior_distance_cm"),

        "ramekin_cm":
            avg(data, "ramekin_distance_cm"),

        "bias_cm":
            avg(data, "spatial_bias_cm"),

        "bias_after_grasp_cm":
            avg(grasped, "spatial_bias_cm"),

        "normalized_bias":
            avg(data, "normalized_bias"),

        "historical_region_pct": (
            100 * avg(data, "historical_region")
            if avg(data, "historical_region")
            is not None else None
        ),

        "historical_region_after_grasp_pct": (
            100 * avg(grasped, "historical_region")
            if avg(grasped, "historical_region")
            is not None else None
        ),

        "lift_cm":
            avg(data, "max_lift_cm"),

        "success_steps":
            avg(data, "steps_to_success"),

        "eef_path_cm":
            avg(data, "eef_path_cm"),

        "successful_eef_path_cm":
            avg([
                r for r in data
                if r["success"]
            ], "eef_path_cm"),

        "direction_alignment":
            avg(data, "direction_alignment"),

        "direction_valid_episodes": sum(
            r["direction_alignment"] is not None
            for r in data
        ),

        "inference_ms":
            avg(data, "mean_inference_ms"),
    }


def subset(model, group=None, tid=None):

    return [
        r for r in rows
        if r["model"] == model
        and (group is None or r["group"] == group)
        and (tid is None or r["task_id"] == tid)
    ]


def fmt(x):

    if x is None:
        return "N/A"

    if isinstance(x, (int, bool)):
        return str(x)

    return f"{x:.2f}"


def write_csv(path, data):

    with path.open("w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(data[0]),
        )

        writer.writeheader()
        writer.writerows(data)


summaries = []

for model in MODELS:

    for group in ["standard", "swap"]:

        for tid in [7, 9, None]:

            a = aggregate(
                subset(model, group, tid)
            )

            summaries.append({
                "model": model,
                "group": group,
                "task_id": (
                    tid if tid is not None
                    else "all"
                ),
                **a,
            })


print("\n===== 1. TASK SUCCESS =====")

for a in summaries:

    print(
        a["model"],
        a["group"],
        "Task", a["task_id"],
        f'{a["successes"]}/{a["n"]}',
        "SR=" + fmt(a["sr_pct"]) + "%",
        "95% CI=[" +
        fmt(a["sr_ci95_low"]) + ", " +
        fmt(a["sr_ci95_high"]) + "]",
    )


print("\n===== 2. SWAP SPATIAL BIAS =====")

for model in MODELS:

    for tid in [7, 9, None]:

        a = aggregate(
            subset(model, "swap", tid)
        )

        print(
            model,
            "Task", tid or "all",
            "GD=", fmt(a["goal_cm"]),
            "HPD=", fmt(a["prior_cm"]),
            "Bias=", fmt(a["bias_cm"]),
            "NSB=", fmt(a["normalized_bias"]),
            "HRR=", fmt(
                a["historical_region_pct"]
            ),
            "Grasped_GD=", fmt(
                a["goal_after_grasp_cm"]
            ),
            "Grasped_Bias=", fmt(
                a["bias_after_grasp_cm"]
            ),
            "Grasped_HRR=", fmt(
                a["historical_region_after_grasp_pct"]
            ),
        )


print("\n===== 3. MANIPULATION =====")

for model in MODELS:

    for group in ["standard", "swap"]:

        a = aggregate(
            subset(model, group)
        )

        print(
            model, group,
            "GSR=", fmt(a["grasp_sr_pct"]),
            "CPSR=", fmt(
                a["conditional_placement_pct"]
            ),
            "MaxLift=", fmt(a["lift_cm"]),
            "SR=", fmt(a["sr_pct"]),
        )


print("\n===== 4. EFFICIENCY =====")

for model in MODELS:

    for group in ["standard", "swap"]:

        a = aggregate(
            subset(model, group)
        )

        print(
            model, group,
            "SuccessSteps=", fmt(
                a["success_steps"]
            ),
            "EEFPath_cm=", fmt(
                a["eef_path_cm"]
            ),
            "SuccessfulPath_cm=", fmt(
                a["successful_eef_path_cm"]
            ),
            "Direction=", fmt(
                a["direction_alignment"]
            ),
            "DirectionN=",
            a["direction_valid_episodes"],
            "Inference_ms=", fmt(
                a["inference_ms"]
            ),
        )


print("\n===== 5. FAILURE DISTRIBUTION =====")

for model in MODELS:

    for group in ["standard", "swap"]:

        failure = Counter(
            r["failure_type"]
            for r in subset(model, group)
            if not r["success"]
        )

        print(
            model, group, dict(failure)
        )


print("\n===== 6. GENERALIZATION =====")

performance = {}

base_std = aggregate(
    subset("M0_baseline", "standard")
)["sr_pct"]

base_swap = aggregate(
    subset("M0_baseline", "swap")
)["sr_pct"]

for model in MODELS:

    std = aggregate(
        subset(model, "standard")
    )["sr_pct"]

    swap = aggregate(
        subset(model, "swap")
    )["sr_pct"]

    performance[model] = {
        "standard_sr": std,
        "swap_sr": swap,
        "gap_pp": std - swap,

        "ood_improvement_pp":
            swap - base_swap,

        "standard_change_pp":
            std - base_std,

        "standard_retention_pct":
            percent(std, base_std),
    }

    print(
        model,
        {
            k: fmt(v)
            for k, v in performance[model].items()
        },
    )

gain = (
    performance["M2_counterfactual"]["swap_sr"]
    - performance["M1_standard"]["swap_sr"]
)

print(
    "Counterfactual Gain:",
    fmt(gain), "pp"
)


print("\n===== 7. MATCHED EPISODE COMPARISON =====")

for group in ["standard", "swap"]:

    for reference in [
        "M0_baseline",
        "M1_standard",
    ]:

        better = 0
        worse = 0
        same = 0

        goal_changes = []
        bias_changes = []

        for tid in [7, 9]:

            for ep in range(20, 50):

                a = traces[
                    reference, group, tid, ep
                ]["metrics"]

                b = traces[
                    "M2_counterfactual",
                    group, tid, ep
                ]["metrics"]

                if b["success"] > a["success"]:
                    better += 1

                elif b["success"] < a["success"]:
                    worse += 1

                else:
                    same += 1

                goal_changes.append(
                    b["goal_distance_cm"]
                    - a["goal_distance_cm"]
                )

                if (
                    a["spatial_bias_cm"] is not None
                    and b["spatial_bias_cm"] is not None
                ):

                    bias_changes.append(
                        b["spatial_bias_cm"]
                        - a["spatial_bias_cm"]
                    )

        print(
            "M2 vs", reference,
            group,
            "better=", better,
            "worse=", worse,
            "same=", same,
            "delta_goal_cm=",
            fmt(mean(goal_changes)),
            "delta_bias_cm=",
            fmt(mean(bias_changes))
            if bias_changes else "N/A",
        )


write_csv(
    ROOT / "per_episode_metrics.csv",
    rows,
)

write_csv(
    ROOT / "aggregate_metrics.csv",
    summaries,
)

(ROOT / "comparison.json").write_text(
    json.dumps({
        "performance": performance,
        "counterfactual_gain_pp": gain,
    }, indent=2)
)

print("\n[PASS] 360 episodes verified")
print("[SAVED]", ROOT / "per_episode_metrics.csv")
print("[SAVED]", ROOT / "aggregate_metrics.csv")
print("[SAVED]", ROOT / "comparison.json")
