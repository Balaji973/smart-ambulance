import sys
import numpy as np
import libsumo as traci
import env as E

ROUTE = sys.argv[1] if len(sys.argv) > 1 else "results/route_sim.json"
SEEDS = range(101, 111)

configs = [("fixed", 1, 200)] + [("preempt@%d" % d, 0, d) for d in (500, 600, 800, 1000)]
for name, a, dist in configs:
    env = E.AmbulanceEnv(route_file=ROUTE, scale=5.0, decision_s=1, act_dist=dist)
    trips, stops = [], []
    for seed in SEEDS:
        env.reset(seed)
        done = False
        while not done:
            obs, state, r, done, info = env.step([a] * env.n)
        if info["ambulance_s"] is not None:
            trips.append(info["ambulance_s"])
            stops.append(info["stopped_s"])
    env.close()
    print("TUNE %s | finished %d/10 | trip %.0f s | cross-traffic stopped %.0f veh-s"
          % (name, len(trips), np.mean(trips), np.mean(stops)))