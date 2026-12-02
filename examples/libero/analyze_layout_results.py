import csv
import json
import re
from collections import defaultdict
from pathlib import Path

root = Path.home() / "embodied_projects"

manifest_path = (
    root / "LIBERO-plus/experiments/layout_batch_01.json"
)

log_path = (
    root / "openpi/logs/layout_batch_01.log"
)

csv_path = (
    root / "openpi/data/libero/videos/"
           "layout_batch_01/episode_results.csv"
)

manifest = json.loads(manifest_path.read_text())
log = log_path.read_text()

pattern = (
    r"\[OOD_RESULT\]\s+"
    r"task_id=(\d+)\s+"
    r"task=(\S+)\s+"
    r"episode=(\d+)\s+"
    r"success=(True|False)"
)

results = {}

for tid, name, episode, success in re.findall(pattern, log):
    key = int(tid), int(episode)

    if key in results:
        raise RuntimeError(f"Duplicate result: {key}")

    results[key] = {
        "name": name,
        "success": success == "True",
    }

groups = defaultdict(list)
failures = []
missing = []
summary = []

for x in manifest:
    tid = x["task_index"]
    key = (tid, 0)

    if key not in results:
        missing.append(tid)
        continue

    assert results[key]["name"] == x["name"]

    ok = results[key]["success"]

    groups[("type", x["kind"])].append(ok)

    if x["kind"] == "position":
        level = x["generation_level"]

        groups[
            ("generation_level", str(level))
        ].append(ok)

    groups[
        ("difficulty", str(x["difficulty_level"]))
    ].append(ok)

    groups[
        ("base_task", x["base_task"])
    ].append(ok)

    row = dict(x)
    row["success"] = ok
    summary.append(row)

    if not ok:
        failures.append(row)

print("\n===== OVERALL =====")

n = len(summary)
k = sum(x["success"] for x in summary)

print("Completed:", n)
print("Expected:", len(manifest))
print("Missing:", missing)

if n:
    print(f"Success rate: {k}/{n} = {k/n:.1%}")

for category in [
    "type",
    "generation_level",
    "difficulty",
    "base_task",
]:
    print(f"\n===== {category.upper()} =====")

    for (kind, name), values in sorted(groups.items()):
        if kind != category:
            continue

        k = sum(values)
        n = len(values)

        print(f"{name}: {k}/{n} = {k/n:.1%}")

print("\n===== FAILURES =====")

for x in failures:
    print(
        "Task:", x["task_index"],
        "| Type:", x["kind"],
        "| Generation level:", x["generation_level"],
        "| Difficulty:", x["difficulty_level"],
    )
    print(" ", x["name"])

print("\n===== EXECUTION STEPS =====")

if csv_path.exists():
    with csv_path.open() as f:
        rows = list(csv.DictReader(f))

    step_groups = defaultdict(list)

    for row in rows:
        tid = int(row["task_id"])
        key = (tid, int(row["episode_id"]))

        if key in results:
            ok = results[key]["success"]
            step_groups[ok].append(int(row["steps"]))

    for ok, values in step_groups.items():
        print(
            "Success" if ok else "Failure",
            "| Count:", len(values),
            "| Mean steps:", round(sum(values)/len(values), 2),
            "| Min:", min(values),
            "| Max:", max(values),
        )

out = root / "openpi/logs/layout_batch_01_summary.json"
out.write_text(json.dumps(summary, indent=2))

print("\nSaved:", out)

assert not missing, "Evaluation incomplete"
