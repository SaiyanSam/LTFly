from pathlib import Path
import csv

runs = [
    "2026-06-11_16-47-07",
    "2026-06-11_17-09-44",
    "2026-06-11_17-37-24",
    "2026-06-11_17-59-53",
    "2026-06-11_18-23-01",
    "2026-06-11_18-45-30",
    "2026-06-11_19-08-09",
    "2026-06-11_19-30-56",
    "2026-06-11_19-53-44",
    "2026-06-11_20-24-58",
    "2026-06-11_20-53-15",
    "2026-06-11_21-19-24",
    "2026-06-11_21-42-21",
    "2026-06-11_22-05-11",
    "2026-06-11_22-28-19",
    "2026-06-11_22-56-01",
    "2026-06-11_23-19-19",
    "2026-06-11_23-41-41",
    "2026-06-12_00-04-28",
    "2026-06-12_00-26-57",
]

methods = ["Direct", "Visual", "Dynamics", "Joint"]

root = Path.home() / "IsaacLab/logs/rsl_rl/quadcopter_direct"

out = root / "week6_run_mapping.csv"

rows = []
for i, run in enumerate(runs):
    seed = i // 4
    method = methods[i % 4]
    rows.append({
        "run": run,
        "seed": seed,
        "method": method,
        "path": str(root / run),
    })

with out.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["run", "seed", "method", "path"])
    writer.writeheader()
    writer.writerows(rows)

print(f"Saved mapping to: {out}")
for r in rows:
    print(f"{r['seed']} | {r['method']:8s} | {r['run']}")
