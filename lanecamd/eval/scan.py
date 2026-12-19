"""Rank AV2 val logs for rear lane-camera tests: moving vehicles behind in the adjacent lanes, ego moving, flat road."""
import os, math, bisect, collections
import numpy as np, pyarrow.feather as F
veh = {'REGULAR_VEHICLE','LARGE_VEHICLE','TRUCK','BUS','BOX_TRUCK','TRUCK_CAB','SCHOOL_BUS','ARTICULATED_BUS','MOTORCYCLIST'}
def rot(w,x,y,z): return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
rows=[]
for log in sorted(os.listdir('scan')):
    if not os.path.exists(f'scan/{log}/annotations.feather'): continue
    pose = F.read_table(f'scan/{log}/city_SE3_egovehicle.feather').to_pydict()
    ts = pose['timestamp_ns']; P = np.stack([pose['tx_m'],pose['ty_m'],pose['tz_m']],1)
    dur = (ts[-1]-ts[0])/1e9; dist = float(np.linalg.norm(np.diff(P[::10,:2],axis=0),axis=1).sum()); zr = float(P[:,2].max()-P[:,2].min())
    ann = F.read_table(f'scan/{log}/annotations.feather').to_pylist()
    tr = collections.defaultdict(list)
    for a in ann:
        if a['category'] not in veh: continue
        k = min(bisect.bisect_left(ts, a['timestamp_ns']), len(ts)-1)
        R = rot(pose['qw'][k],pose['qx'][k],pose['qy'][k],pose['qz'][k])
        c = R @ np.array([a['tx_m'],a['ty_m'],a['tz_m']]) + P[k]
        tr[a['track_uuid']].append((a['timestamp_ns'], a['tx_m'], a['ty_m'], c[0], c[1]))
    adj = closing = 0; tracks=set()
    for u,t in tr.items():
        t.sort()
        for i in range(1,len(t)):
            dt=(t[i][0]-t[i-1][0])/1e9
            if not 0<dt<0.3: continue
            v_abs = math.hypot(t[i][3]-t[i-1][3], t[i][4]-t[i-1][4])/dt
            x,y = t[i][1], t[i][2]
            if -40 < x < -1 and 1.5 < abs(y) < 5.5 and v_abs > 3:
                adj += 1; tracks.add(u)
                if (t[i][1]-t[i-1][1])/dt > 1: closing += 1     # catching up with us
    rows.append((adj, closing, len(tracks), dist/dur, zr, log))
rows.sort(reverse=True)
print("samples_adjacent_behind  closing  tracks  ego_mps  ego_z_range_m  log")
for r in rows[:12]: print(f"{r[0]:6d} {r[1]:6d} {r[2]:4d} {r[3]:6.1f} {r[4]:6.1f}  {r[5]}")
