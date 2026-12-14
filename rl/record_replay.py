import sys, json
import torch
import env as E
from qmix import AgentNet, act

seeds = [int(s) for s in sys.argv[1:]] or [37, 11, 18]
CKPT = "rl/qmix_v3.pt"

env = E.AmbulanceEnv()
net = env.net
traci = E.traci

agent = AgentNet()
agent.load_state_dict(torch.load(CKPT)["agent"])
agent.eval()

def ll(x, y):
    lon, lat = net.convertXY2LonLat(x, y)
    return [round(lat, 5), round(lon, 5)]

def pos(v):
    p = traci.vehicle.getPosition(v)
    return (p.x, p.y) if hasattr(p, "x") else (p[0], p[1])

route_pts = []
for eid in env.route:
    for pt in net.getEdge(eid).getShape():
        q = ll(pt[0], pt[1])
        if not route_pts or route_pts[-1] != q:
            route_pts.append(q)

out = {"route": route_pts, "signals": None, "runs": {}}

def record(seed, policy):
    obs, state = env.reset(seed)
    if out["signals"] is None:
        out["signals"] = []
        for a in env.agents:
            c = net.getEdge(a["amb_edge"]).getToNode().getCoord()
            out["signals"].append(ll(c[0], c[1]))
    t0 = traci.simulation.getTime()
    frames = []

    def snap(obs):
        amb, cars, stopped = None, [], 0
        for v in traci.vehicle.getIDList():
            x, y = pos(v)
            if v == E.AMB:
                amb = ll(x, y) + [round(traci.vehicle.getSpeed(v), 1)]
                continue
            s = 1 if traci.vehicle.getSpeed(v) < 0.1 else 0
            stopped += s
            cars += ll(x, y) + [s]
        greens = [int(obs[i][4] > 0.5) for i in range(env.n)]
        frames.append([round(traci.simulation.getTime() - t0, 1), amb, stopped,
                       env.stopped_total, greens, cars])

    snap(obs)
    done = False
    while not done:
        obs, state, r, done, info = env.step(policy(obs))
        snap(obs)
    return {"time": info["ambulance_s"], "stopped_total": info["stopped_s"], "frames": frames}

for s in seeds:
    n = record(s, lambda o: [1] * env.n)
    q = record(s, lambda o: act(agent, o, 0.0))
    out["runs"][str(s)] = {"normal": n, "qmix": q}
    print("RECORDED seed %d | normal %s s | qmix %s s" % (s, n["time"], q["time"]), flush=True)
env.close()
json.dump(out, open("web/replay.json", "w"))
print("RECORDED saved web/replay.json")