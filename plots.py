import numpy as np
import matplotlib.pyplot as plt

basic = np.load("results/results_basic.npz")
avoid = np.load("results/results_avoid.npz")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

ax1.plot(basic["t"], basic["err"] * 1000, "r", label="Basic")
ax1.plot(avoid["t"], avoid["err"] * 1000, "b", label="Avoidance")
ax1.set_title("Tracking error")
ax1.set_xlabel("Time (s)")
ax1.set_ylabel("Error (mm)")
ax1.legend()
ax1.grid()

ax2.plot(basic["t"], basic["clear"] * 1000, "r", label="Basic")
ax2.plot(avoid["t"], avoid["clear"] * 1000, "b", label="Avoidance")
ax2.axhline(0, color="k", linestyle="--", label="Touching the ball")
ax2.set_title("Clearance between arm and ball")
ax2.set_xlabel("Time (s)")
ax2.set_ylabel("Clearance (mm)")
ax2.legend()
ax2.grid()

plt.tight_layout()
plt.savefig("results/error_and_clearance.png", dpi=150)

fig2, ax3 = plt.subplots(figsize=(6, 4.5))
ax3.plot(avoid["x_d"][:, 1], avoid["x_d"][:, 2], "g--", linewidth=3, label="Desired path")
ax3.plot(basic["x"][:, 1], basic["x"][:, 2], "r", label="Basic (actual)")
ax3.plot(avoid["x"][:, 1], avoid["x"][:, 2], "b", label="Avoidance (actual)")
ax3.set_title("Hand path from A to B (side view)")
ax3.set_xlabel("y (m)")
ax3.set_ylabel("z (m)")
ax3.legend()
ax3.grid()
plt.tight_layout()
plt.savefig("results/hand_path.png", dpi=150)

print("saved results/error_and_clearance.png and results/hand_path.png")
