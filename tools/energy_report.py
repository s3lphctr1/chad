# Summarizes probe/energy.sh output: average battery power per phase.
# usage: python energy_report.py energy.log
import collections, sys

rows = [l.split() for l in open(sys.argv[1]) if l.startswith("S ")]
ph = collections.OrderedDict()
for r in rows:
    ph.setdefault(r[1], []).append((int(r[2]), int(r[3]), int(r[4]), int(r[5]), int(r[6]) if len(r) > 6 else 0))
for name, v in ph.items():
    dq = (v[0][4] - v[-1][4]) / 1e6  # Ah used, from the charge counter (uAh)
    dt = v[-1][0] - v[0][0]
    vm = sum(x[2] for x in v) / len(v) / 1e3
    if v[0][4] and dt: print(f"{name:6s} charge counter: {dq * 1e3:7.2f} mAh in {dt} s = {dq * vm * 3600 / dt:6.2f} W")
    cur = [x[1] for x in v]
    p = [-c / 1e6 * u / 1e3 for (_, c, u, *_) in v]  # watts from the battery; current < 0 = discharging
    print(f"{name:6s} samples {len(v):3d}  current uA first {cur[0]:8d} last {cur[-1]:8d} min {min(cur):8d} max {max(cur):8d}"
          f"  distinct {len(set(cur)):2d}  mean power {sum(p) / len(p):6.2f} W  temp {v[0][3] / 10}-{v[-1][3] / 10} C")
