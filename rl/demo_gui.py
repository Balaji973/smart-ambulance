import sys, json
import traci, sumolib

folder, route_file, mode = sys.argv[1], sys.argv[2], sys.argv[3]
seed = sys.argv[4] if len(sys.argv) > 4 else "1"
D = float(sys.argv[5]) if len(sys.argv) > 5 else 500.0
scale = sys.argv[6] if len(sys.argv) > 6 else "5"
AMB, HOLD_S = "ambulance_1", 20

net = sumolib.net.readNet(folder + "/osm.net.xml.gz")
route = json.load(open(route_file))
cum, d = {}, 0.0
for eid in route:
    d += net.getEdge(eid).getLength()
    cum[eid] = d

def build_plan():
    plan = []
    for tls in traci.trafficlight.getIDList():
        links = traci.trafficlight.getControlledLinks(tls)
        idxs, hit = [], None
        for idx, group in enumerate(links):
            for (inl, outl, via) in group:
                ie, oe = inl.rsplit("_", 1)[0], outl.rsplit("_", 1)[0]
                if ie in cum and oe in route and route.index(oe) == route.index(ie) + 1:
                    idxs.append(idx)
                    hit = ie
        if hit:
            current = traci.trafficlight.getProgram(tls)
            phase = None
            for logic in traci.trafficlight.getAllProgramLogics(tls):
                if logic.programID == current:
                    for i, ph in enumerate(logic.phases):
                        if all(ph.state[j] in "Gg" for j in idxs):
                            phase = i
                            break
            if phase is not None:
                plan.append((tls, idxs, cum[hit], phase))
    return plan

traci.start(["sumo-gui", "-c", folder + "/osm.sumocfg", "--seed", seed, "--scale", scale,
             "--no-warnings", "--delay", "60"])
for _ in range(100):
    traci.simulationStep()
traci.route.add("amb_route", route)
traci.vehicletype.copy("DEFAULT_VEHTYPE", "ambulance")
traci.vehicletype.setColor("ambulance", (255, 0, 0, 255))
traci.vehicle.add(AMB, "amb_route", typeID="ambulance")
plan = build_plan()
print("MODE", mode, "| seed", seed, "| controlled signals on route:", len(plan))

last, tracked, travel = {}, False, None
start = traci.simulation.getTime()
while traci.simulation.getMinExpectedNumber() > 0:
    traci.simulationStep()
    now = traci.simulation.getTime()
    if AMB in traci.vehicle.getIDList():
        if not tracked:
            try:
                traci.gui.trackVehicle("View #0", AMB)
                traci.gui.setZoom("View #0", 1500)
            except Exception:
                pass
            tracked = True
        if mode == "coord":
            pos = traci.vehicle.getDistance(AMB)
            for tls, idxs, dd, phase in plan:
                gap = dd - pos
                if 0 <= gap <= D and now - last.get(tls, -999) >= HOLD_S:
                    st = traci.trafficlight.getRedYellowGreenState(tls)
                    if not all(st[j] in "Gg" for j in idxs):
                        traci.trafficlight.setPhase(tls, phase)
                        traci.trafficlight.setPhaseDuration(tls, HOLD_S)
                    last[tls] = now
    if AMB in traci.simulation.getArrivedIDList():
        travel = now - start
        break
    if now - start > 1200:
        break

print("RESULT mode %s | seed %s | time to hospital: %s s" % (mode, seed, travel))
input("Press Enter to close the window...")
traci.close()