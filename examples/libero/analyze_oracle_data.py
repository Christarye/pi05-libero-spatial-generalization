import argparse
import json
from pathlib import Path
from collections import defaultdict, Counter
from statistics import mean

parser = argparse.ArgumentParser()
parser.add_argument("--tag", required=True)
parser.add_argument("--budget", type=int, default=220)
args = parser.parse_args()

root = Path(
    "data/lora/oracle_diagnostics"
) / args.tag

files = sorted(root.glob("*.json"))

assert files, f"No reports found: {root}"

groups = defaultdict(list)
failures = Counter()
phase_steps = defaultdict(list)

for p in files:

    d = json.loads(p.read_text())

    first_success = next(
        (
            r["step"] + 1
            for r in d["records"]
            if r["predicate_after"]
        ),
        None,
    )

    success = bool(d["success"])
    steps = d["num_steps"]

    row = {
        "success": success,
        "first_success": first_success,
        "steps": steps,
        "goal_cm": d["final_goal_cm"],
        "within_budget": (
            success
            and first_success is not None
            and first_success <= args.budget
        ),
        "full_within_budget": (
            success
            and steps <= args.budget
        ),
    }

    groups[
        d.get("group", "swap"),
        d["task_id"]
    ].append(row)

    if success:
        for phase, count in d["phase_counts"].items():
            phase_steps[phase].append(count)
    else:
        failures[d["reason"]] += 1

    print(
        p.stem,
        f"success={success}",
        f"first_success={first_success}",
        f"total_steps={steps}",
        f"goal={d['final_goal_cm']:.2f}cm",
        f"reason={d['reason']}",
    )

print("\n===== TASK SUMMARY =====")

all_rows = []

for (group, tid), rows in sorted(groups.items()):

    all_rows.extend(rows)

    successful = [
        r for r in rows if r["success"]
    ]

    n = len(rows)
    k = len(successful)

    within = sum(
        r["within_budget"] for r in rows
    )

    print(
        f"{group} Task {tid}:",
        f"success={k}/{n}",
        f"within_budget={within}/{n}",
    )

    if successful:

        print(
            "  Mean successful steps:",
            round(mean(
                r["steps"] for r in successful
            ), 2),
        )

        print(
            "  Mean goal distance:",
            round(mean(
                r["goal_cm"] for r in successful
            ), 3),
            "cm",
        )

print("\n===== OVERALL SUMMARY =====")

print("Attempts:", len(all_rows))

print(
    "Stable successes:",
    sum(r["success"] for r in all_rows)
)

print(
    f"Successful within {args.budget} steps:",
    sum(r["within_budget"] for r in all_rows)
)

print(
    f"Complete demonstrations within {args.budget} steps:",
    sum(r["full_within_budget"] for r in all_rows)
)

print("\n===== MEAN SUCCESSFUL PHASE LENGTH =====")

for phase, counts in phase_steps.items():
    print(phase, round(mean(counts), 2))

print("\n===== FAILURE REASONS =====")

print(dict(failures))
