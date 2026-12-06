import numpy as np                 # brings in numpy to load the saved results
import matplotlib.pyplot as plt    # brings in matplotlib to draw the plots

# ---------------- KEY: what the variables mean ----------------
# t     : time (s)
# err   : how far the hand is from where it should be (m)
# clear : gap between the arm and the ball (m), negative = hitting
# x     : where the hand actually was, x_d = where it should have been
# ----------------------------------------------------------------

# Loads the results that simulate.py saved for each controller
basic = np.load("results/results_basic.npz")   # loads the basic controller run
avoid = np.load("results/results_avoid.npz")   # loads the avoidance controller run

# ---- Plot 1 and 2: tracking error and clearance side by side ----
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))   # makes one figure with 2 plots next to each other

ax1.plot(basic["t"], basic["err"] * 1000, "r", label="Basic")       # draws the basic error in red (x1000 to turn m into mm)
ax1.plot(avoid["t"], avoid["err"] * 1000, "b", label="Avoidance")   # draws the avoidance error in blue
ax1.set_title("Tracking error")      # sets the title
ax1.set_xlabel("Time (s)")           # labels the x axis
ax1.set_ylabel("Error (mm)")         # labels the y axis
ax1.legend()                         # shows which color is which controller
ax1.grid()                           # adds grid lines so it's easier to read

ax2.plot(basic["t"], basic["clear"] * 1000, "r", label="Basic")       # draws the basic clearance in red
ax2.plot(avoid["t"], avoid["clear"] * 1000, "b", label="Avoidance")   # draws the avoidance clearance in blue
ax2.axhline(0, color="k", linestyle="--", label="Touching the ball")  # draws a dashed line at 0, below it means the arm is hitting the ball
ax2.set_title("Clearance between arm and ball")   # sets the title
ax2.set_xlabel("Time (s)")                        # labels the x axis
ax2.set_ylabel("Clearance (mm)")                  # labels the y axis
ax2.legend()                                      # shows which color is which
ax2.grid()                                        # adds grid lines

plt.tight_layout()                                          # spaces the plots so the labels don't overlap
plt.savefig("results/error_and_clearance.png", dpi=150)     # saves the figure as a picture

# ---- Plot 3: the hand path, desired vs actual ----
fig2, ax3 = plt.subplots(figsize=(6, 4.5))   # makes a second figure with one plot
# column 1 is y (sideways) and column 2 is z (up), so this shows the path from the side
ax3.plot(avoid["x_d"][:, 1], avoid["x_d"][:, 2], "g--", linewidth=3, label="Desired path")   # draws the desired line A to B in green dashes
ax3.plot(basic["x"][:, 1], basic["x"][:, 2], "r", label="Basic (actual)")                   # draws where the hand really went with the basic controller
ax3.plot(avoid["x"][:, 1], avoid["x"][:, 2], "b", label="Avoidance (actual)")               # draws where the hand really went with the avoidance controller
ax3.set_title("Hand path from A to B (side view)")   # sets the title
ax3.set_xlabel("y (m)")                              # labels the x axis
ax3.set_ylabel("z (m)")                              # labels the y axis
ax3.legend()                                         # shows which line is which
ax3.grid()                                           # adds grid lines
plt.tight_layout()                                   # spaces it out
plt.savefig("results/hand_path.png", dpi=150)        # saves the figure as a picture

print("saved results/error_and_clearance.png and results/hand_path.png")   # tells us the plots were saved
