import sys
import numpy as np
import pandas as pd
import libsumo as traci
import env as E

ROUTE = sys.argv[1]
D = int(sys.argv[2])
SEEDS = range(41, 71)       # fresh seeds: run this once

rows = []
for name, a, dist in (("fixed", 1, 200), ("preempt@%d" % D, 0, D)):
    env = E.AmbulanceEnv(route_file=ROUTE, scale=5.0, decision_s=1, act_dist=dist)
    for seed in SEEDS:
        env.reset(seed)
        done = False
        while not done:
            obs, state, r, done, info = env.step([a] * env.n)
        amb = info["ambulance_s"] if info["ambulance_s"] is not None else float("nan")
        rows.append([name, seed, amb, info["stopped_s"]])
    env.close()

d = pd.DataFrame(rows, columns=["method", "seed", "ambulance_s", "stopped_vehicle_s"])
d["stopped_per_s"] = d.stopped_vehicle_s / d.ambulance_s
d.to_csv("results/test_trigger_%d.csv" % D, index=False)
table = d.groupby("method")[["ambulance_s", "stopped_vehicle_s", "stopped_per_s"]].mean().round(2).to_string()
for line in table.splitlines():
    print("TEST", line)
p = d.pivot(index="seed", columns="method", values="ambulance_s")
diff = p["fixed"] - p["preempt@%d" % D]
n = int(diff.notna().sum())
print("TEST preempt beats fixed on %d of %d seeds | mean saving %.1f s | standard error %.1f s"
      % (int((diff > 0).sum()), n, diff.mean(), diff.std() / np.sqrt(n)))