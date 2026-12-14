import sys, json
import sumolib

folder = sys.argv[1]
o_lat, o_lon, h_lat, h_lon = [float(x) for x in sys.argv[2:6]]
out = sys.argv[6]
net = sumolib.net.readNet(folder + "/osm.net.xml.gz")

def nearest_edge(lat, lon):
    x, y = net.convertLonLat2XY(lon, lat)
    for r in (30, 60, 120, 250, 500):
        cands = [(d, e) for e, d in net.getNeighboringEdges(x, y, r) if e.allows("passenger")]
        if cands:
            cands.sort(key=lambda t: t[0])
            return cands[0][1]
    raise SystemExit("No road near that point. Is it inside the map?")

a, b = nearest_edge(o_lat, o_lon), nearest_edge(h_lat, h_lon)
path, cost = net.getShortestPath(a, b, vClass="passenger")
if not path:
    raise SystemExit("No route between the two points.")
ids = [e.getID() for e in path]
json.dump(ids, open(out, "w"))
length = sum(e.getLength() for e in path)
crossed = sum(1 for e in path[:-1] if e.getToNode().getType().startswith("traffic_light"))
print("ROUTE saved", out, "| length %.0f m | edges %d | signals crossed %d" % (length, len(ids), crossed))