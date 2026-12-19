"""Compare lanecamd's objects with AV2 ground truth: evalcam.py <log> <camera> [--run]
--run: run lanecamd on poco2 over small/<camera> first (writes out/<camera>.txt)."""
import sys, json, math, subprocess, bisect, collections
import numpy as np, pyarrow.feather as F
log, cam = sys.argv[1:3]; W = 800
def rot(q):
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
intr = next(r for r in F.read_table(f"{log}/calibration/intrinsics.feather").to_pylist() if r['sensor_name'] == cam)
ext = next(r for r in F.read_table(f"{log}/calibration/egovehicle_SE3_sensor.feather").to_pylist() if r['sensor_name'] == cam)
s = W / intr['width_px']; R = rot((ext['qw'], ext['qx'], ext['qy'], ext['qz'])); b = R[:, 2]
yaw = math.atan2(b[1], b[0]); pitch = -math.asin(b[2])
ann = F.read_table(f"{log}/annotations.feather").to_pylist()
veh = {'REGULAR_VEHICLE', 'LARGE_VEHICLE', 'TRUCK', 'BUS', 'BOX_TRUCK', 'TRUCK_CAB', 'VEHICULAR_TRAILER', 'SCHOOL_BUS', 'ARTICULATED_BUS', 'MOTORCYCLE', 'MOTORCYCLIST'}
ground_z = float(np.median([a['tz_m'] - a['height_m'] / 2 for a in ann if a['category'] in veh]))
near = [a['tz_m'] - a['height_m'] / 2 for a in ann if a['category'] in veh and math.hypot(a['tx_m'], a['ty_m']) < 12]
ground_z = float(np.median(near)) if len(near) > 20 else -0.33   # AV2 ego origin: rear axle, about 0.33 m up
height = ext['tz_m'] - ground_z
args = f"--focal {intr['fx_px']*s:.1f} --cx {intr['cx_px']*s:.1f} --cy {intr['cy_px']*s:.1f} --height {height:.2f} --pitch {math.degrees(pitch):.2f} --max-range 80"
side = 'left' if 'left' in cam else 'right'
args += f" --mount {ext['tx_m']:.2f},{ext['ty_m']:.2f},{math.degrees(yaw):.1f} --side {side}"
print(f"{cam}: yaw {math.degrees(yaw):.0f} deg, pitch {math.degrees(pitch):.1f} deg down, lens {height:.2f} m above the road; {args}")
if '--run' in sys.argv:
    out = subprocess.run(["ssh", "user@10.42.0.94", f"cd ~/lanecam && ./lanecamd --images av2/small-{log[:8]}/{cam} --models models --name {cam} {args}"], capture_output=True, text=True, timeout=110)
    print(out.stderr.strip()); open(f"out/{log[:8]}-{cam}.txt", "w").write(out.stdout)
# ground truth tracks in the camera's ground frame (x along the boresight on the road, y left)
c, sn = math.cos(yaw), math.sin(yaw)
tracks = collections.defaultdict(list)
for a in ann:
    if a['category'] not in veh: continue
    dx, dy = a['tx_m'] - ext['tx_m'], a['ty_m'] - ext['ty_m']
    hd = math.atan2(2*(a['qw']*a['qz'] + a['qx']*a['qy']), 1 - 2*(a['qy']**2 + a['qz']**2)) - yaw
    tracks[a['track_uuid']].append((a['timestamp_ns'], c*dx + sn*dy, -sn*dx + c*dy, hd, a['length_m'], a['width_m']))
for t in tracks.values(): t.sort()
def gt_at(ts):
    out = []
    for u, t in tracks.items():
        k = bisect.bisect(t, (ts,))
        if k == 0 or k == len(t) or t[k][0] - t[k-1][0] > 0.25e9: continue
        a, bb = t[k-1], t[k]; f = (ts - a[0]) / (bb[0] - a[0]); dt = (bb[0] - a[0]) / 1e9
        x, y = a[1] + f*(bb[1]-a[1]), a[2] + f*(bb[2]-a[2])
        r = math.hypot(x, y); ux, uy = x / r, y / r
        half = abs(a[4]/2 * (ux*math.cos(a[3]) + uy*math.sin(a[3]))) + abs(a[5]/2 * (-ux*math.sin(a[3]) + uy*math.cos(a[3])))
        out.append(dict(u=u, x=x - ux*half, y=y - uy*half, vx=(bb[1]-a[1])/dt, vy=(bb[2]-a[2])/dt, cx=x, cy=y))
    return out
rows = []; n_obj = n_frames = 0
for line in open(f"out/{log[:8]}-{cam}.txt"):
    ts, js = line.split("\t", 1); ts = int(ts); n_frames += 1
    gts = gt_at(ts); used = set()
    for o in json.loads(js)['objects']:
        n_obj += 1; best = None
        for g in gts:
            if g['u'] in used: continue
            dbear = abs(math.degrees(math.atan2(o['y_m'], o['x_m']) - math.atan2(g['y'], g['x'])))
            dr = abs(math.hypot(o['x_m'], o['y_m']) - math.hypot(g['x'], g['y']))
            if dbear < 4 and dr < 0.5 * math.hypot(g['x'], g['y']) + 2 and (best is None or dbear + dr / 5 < best[0]): best = (dbear + dr / 5, g)
        if best:
            g = best[1]; used.add(g['u'])
            rows.append((math.hypot(g['x'], g['y']), o['x_m'] - g['x'], o['y_m'] - g['y'], o['vx_mps'] - g['vx'], o['vy_mps'] - g['vy'], g['vx']))
rows = np.array(rows) if rows else np.zeros((0, 6))
print(f"{n_frames} frames, {n_obj} objects reported, {len(rows)} matched to a ground-truth vehicle ({100*len(rows)/max(n_obj,1):.0f} %)")
print("range m   n    along-view err: median / |err| p50 / p90     across err |p50| / p90    speed-along err |p50| / p90 (m/s)")
for lo, hi in ((0, 10), (10, 20), (20, 35), (35, 80)):
    m = rows[(rows[:, 0] >= lo) & (rows[:, 0] < hi)]
    if len(m) < 5: print(f"{lo:3d}-{hi:<3d} {len(m):4d}"); continue
    q = lambda v, p: np.percentile(np.abs(v), p)
    print(f"{lo:3d}-{hi:<3d} {len(m):4d}    {np.median(m[:,1]):+6.1f} / {q(m[:,1],50):5.1f} / {q(m[:,1],90):5.1f} m          {q(m[:,2],50):4.1f} / {q(m[:,2],90):4.1f} m          {q(m[:,3],50):4.1f} / {q(m[:,3],90):4.1f}")

# lane guard against the same rule applied to the ground truth (vehicles inside this camera's field of view)
LN, LF, ZF, ZR, RNG, TTC = 1.4, 5.0, 3.0, -6.0, 40.0, 4.0
half_fov = math.atan(W / 2 / (intr['fx_px'] * s)); sg = 1 if side == 'left' else -1
def gt_guard(ts):
    rank = 0
    for g in gt_at(ts):
        if abs(math.atan2(g['y'], g['x'])) > half_fov - 0.03: continue
        X = ext['tx_m'] + g['x']*c - g['y']*sn; Y = (ext['ty_m'] + g['x']*sn + g['y']*c) * sg; VX = g['vx']*c - g['vy']*sn
        if not (LN <= Y <= LF) or X > ZF or X < -RNG: continue
        if X >= ZR: rank = 2
        elif VX > 0.5 and (ZR - X) / VX <= TTC: rank = max(rank, 1)
    return rank
names = ['clear', 'closing', 'occupied']; conf = np.zeros((3, 3), int)
for line in open(f"out/{log[:8]}-{cam}.txt"):
    ts, js = line.split("\t", 1)
    conf[gt_guard(int(ts)), names.index(json.loads(js)['lane_guard']['state'])] += 1
print("lane guard, frames:  truth \\ ours   clear closing occupied")
for i in range(3): print(f"{names[i]:>32s} {conf[i,0]:7d} {conf[i,1]:7d} {conf[i,2]:8d}")
busy_t = conf[1:].sum(); free_t = conf[0].sum()
print(f"lane not free in truth: {busy_t} frames, we said clear in {conf[1:,0].sum()} ({100*conf[1:,0].sum()/max(busy_t,1):.0f} % missed); "
      f"lane free in truth: {free_t} frames, we blocked {conf[0,1:].sum()} ({100*conf[0,1:].sum()/max(free_t,1):.0f} % false alarm)")
