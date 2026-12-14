import os, sys
import traci

_real_start = traci.start
def _gui_start(cmd, *a, **k):
    cmd = list(cmd)
    cmd[0] = "sumo-gui"
    cmd += ["--delay", "60"]
    return _real_start(cmd, *a, **k)
traci.start = _gui_start
sys.modules["libsumo"] = traci          # makes env.py use the GUI-capable traci

import torch
import env as E
from qmix import AgentNet, act

mode = sys.argv[1]                       # normal or qmix
seed = int(sys.argv[2])
ckpt = sys.argv[3] if len(sys.argv) > 3 else "rl/qmix_v3.pt"

env = E.AmbulanceEnv()
if mode == "qmix":
    agent = AgentNet()
    agent.load_state_dict(torch.load(ckpt)["agent"])
    agent.eval()
    policy = lambda o: act(agent, o, 0.0)
else:
    policy = lambda o: [1] * env.n

obs, state = env.reset(seed)
tracked, done = False, False
while not done:
    obs, state, r, done, info = env.step(policy(obs))
    if not tracked:
        try:
            traci.gui.trackVehicle("View #0", E.AMB)
            traci.gui.setZoom("View #0", 1500)
            tracked = True
        except Exception:
            pass
    t = int(traci.simulation.getTime())
    if t % 20 == 0:
        stopped_now = sum(1 for v in traci.vehicle.getIDList() if traci.vehicle.getSpeed(v) < 0.1)
        print("LIVE %s | t=%d s | vehicles stopped now: %d" % (mode, t, stopped_now), flush=True)

print("RESULT %s | seed %d | ambulance time %s s | other vehicles stopped (total vehicle-seconds) %d"
      % (mode, seed, info["ambulance_s"], info["stopped_s"]), flush=True)
try:
    traci.gui.screenshot("View #0", os.path.abspath("results/demo_%s_%d.png" % (mode, seed)))
except Exception:
    pass
input("Press Enter to close the window...")
env.close()