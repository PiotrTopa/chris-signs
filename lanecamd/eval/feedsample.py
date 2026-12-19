"""On the car phone: feed the recorded ego motion to the integrator and log its tracks while a rear-camera replay posts objects.
feedsample.py <ego.json> <sensor> <seconds>"""
import json, sys, time, urllib.request
ego = json.load(open(sys.argv[1])); sensor = sys.argv[2]; dur = float(sys.argv[3])
U = "http://127.0.0.1:8090"
def post(m):
    try: urllib.request.urlopen(urllib.request.Request(U + "/v2/vehicle", json.dumps(m).encode(), {"Content-Type": "application/json"}), timeout=1).read()
    except Exception as e: return str(e)
def get(t):
    try: return json.loads(urllib.request.urlopen(U + "/v2/" + t, timeout=1).read())
    except Exception as e: return {"error": str(e)}
t_start = time.time(); t0 = None; out = open("/tmp/tracks.log", "w"); n = 0; err = None
while time.time() - t_start < dur:
    now = time.time(); rel = (now - t0) if t0 else 0.0
    k = min(len(ego) - 1, int(rel / 0.05)); _, v, w = ego[k]
    err = post({"type": "motion", "speed_mps": v, "yaw_rate_rps": w, "gear": "D", "source": "av2-replay"}) or err
    n += 1
    if n % 4 == 0:
        tr = get("tracks")
        if t0 is None and tr.get("sensors", {}).get(sensor, {}).get("scans"): t0 = now - 0.2
        out.write(json.dumps({"rel": round(rel, 2) if t0 else None, "tracks": tr}) + "\n")
    time.sleep(max(0, 0.05 - (time.time() - now)))
print("motion posts", n, "last error", err, "replay seen", t0 is not None)
