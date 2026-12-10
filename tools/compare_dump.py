# Compares the C engine dump (x_<l>.bin, logits.bin) with the numpy reference dump (x_<l>.npy, logits.npy).
# usage: python compare_dump.py <c_dir> <py_dir>
import os, sys
import numpy as np

c, p = sys.argv[1], sys.argv[2]
worst = 0.0
l = 0
while os.path.exists(f"{p}/x_{l}.npy"):
    a, b = np.fromfile(f"{c}/x_{l}.bin", np.float32), np.load(f"{p}/x_{l}.npy")
    e = float(np.linalg.norm(a - b) / np.linalg.norm(b))
    worst = max(worst, e)
    print(f"layer {l:2d} rel err {e:.2e}")
    l += 1
a, b = np.fromfile(f"{c}/logits.bin", np.float32), np.load(f"{p}/logits.npy")
print("logits rel err %.2e" % float(np.linalg.norm(a - b) / np.linalg.norm(b)))
print("top5 C ", np.argsort(-a)[:5].tolist())
print("top5 py", np.argsort(-b)[:5].tolist())
print("worst layer rel err %.2e -> %s" % (worst, "OK" if worst < 1e-2 and np.argmax(a) == np.argmax(b) else "MISMATCH"))
