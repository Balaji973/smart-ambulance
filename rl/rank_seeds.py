import sys
import numpy as np
import pandas as pd
import env as E

folder, route, D = sys.argv[1], sys.argv[2], int(sys.argv[3])
E.CFG = folder + "/osm.sumocfg"
E.NET = folder + "/osm.net.xml.gz"
SEEDS = range(41, 71)

rows = []
for name, a, dist in (("normal", 1, 200), ("coord", 0, D)):
    env = E.AmbulanceEnv(route_file=route, scale=5.0, decision_s=1, act_dist=dist)
    for seed in SEEDS:
        env.reset(seed)
        done = False
        while not done:
            obs, state, r, done, info = env.step([a] * env.n)
        amb = info["ambulance_s"] if info["ambulance_s"] is not None else float("nan")
        rows.append([name, seed, amb])
    env.close()

d = pd.DataFrame(rows, columns=["method", "seed", "ambulance_s"])
p = d.pivot(index="seed", columns="method", values="ambulance_s").dropna()
p["saving_s"] = p["normal"] - p["coord"]
p["saving_pct"] = 100 * p["saving_s"] / p["normal"]
p.round(1).to_csv("results/seed_ranking.csv")

best = p["saving_s"].idxmax()
worst = p["saving_s"].idxmin()
med = (p["saving_s"] - p["saving_s"].median()).abs().idxmin()
for label, s in (("BEST", best), ("MEDIAN", med), ("WORST", worst)):
    print("RANK %s seed %d | normal %.0f s | coordinated %.0f s | saving %.0f s (%.1f%%)"
          % (label, s, p.loc[s, "normal"], p.loc[s, "coord"], p.loc[s, "saving_s"], p.loc[s, "saving_pct"]))
n = len(p)
print("RANK ALL %d seeds | average saving %.1f s (%.1f%%) | coordinated faster on %d of %d"
      % (n, p["saving_s"].mean(), 100 * p["saving_s"].mean() / p["normal"].mean(), int((p["saving_s"] > 0).sum()), n))