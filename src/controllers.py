# numpy does the matrix and vector math
import numpy as np

# ---------------- KEY: what the variables mean ----------------
# theta      : the 7 joint angles (rad)
# theta_dot  : the 7 joint speeds (rad/s),what the controller outputs
# x          : where the hand is (x, y, z in m)
# x_d        : where the hand should be on the path (desired position)
# v_d        : how fast the hand should move along the path (desired speed)
# x_dot      : hand speed we ask for = v_d + K (x_d - x)
# A, B       : start and end points of the path
# t          : time (s)
# duration   : time to go from A to B (s)
# J          : jacobian, joint speeds -> hand speed
# J_pinv     : pseudoinverse of J, hand speed -> joint speeds
# N          : null space (moves the arm without moving the hand)
# b          : push away from the ball
# frames     : list of 4x4 matrices from fk, frames[7] is the hand
# p          : closest point on an arm piece to the ball
# n          : unit direction from the ball center to p (away from the ball)
# clearance  : gap between an arm piece and the ball, negative = hitting
# center     : ball center (m), sphere_r = ball radius, link_r = arm tube radius
# ----------------------------------------------------------------

# the kinematics functions I wrote in kinematics.py called 
from kinematics import fk, jacobian, link_distances, min_clearance, JOINT_LOWER, JOINT_UPPER

# Controller settings
K = 5.0         # sets how hard the hand gets pulled back to the line when it drifts
RHO = 0.01      # damping (rho) for the pseudoinverse (Lecture 20)

# Avoidance settings
D_SAFE = 0.08   # if a piece of the arm gets closer than 8 cm to the ball, it starts getting pushed away
GAIN = 800.0    # how hard the arm gets pushed away from the ball
K_LIM = 2.0     # how hard a joint gets pushed back when it's near its limit
MARGIN = 0.3    # how close (rad) a joint can get to its limit before the push back starts


# Desired path: a straight line from A to B at constant speed (linear trajectory, Lecture 20).
def desired(t, A, B, duration):
    if t < duration:                         # checks if the hand is still moving from A to B
        x_d = A + (t / duration) * (B - A)   # calculates where the hand should be on the line right now
        v_d = (B - A) / duration             # calculates the constant speed it should move at
    else:                                    # once the time is up
        x_d = B                              # keeps the hand at B
        v_d = np.zeros(3)                    # sets the speed to zero so it stops
    return x_d, v_d                          # gives back the target position and speed


# Damped pseudoinverse: J+ = J^T (J J^T + rho^2 I)^-1 (Lecture 16 and 20).

def damped_pinv(J):
     M = J @ J.T + RHO**2 * np.eye(3)   # builds the 3x3 matrix and adds rho^2 so it never becomes 0
     X = np.linalg.solve(M, J)          # solves M X = J instead of inverting M (more accurate)
     return X.T                         # flips X to get J+ and gives it back


# Basic controller: theta_dot = J+ x_dot. It only cares about the hand, not the elbow,
# that's why the arm runs into the ball.
def basic_controller(theta, t, A, B, duration):
    frames = fk(theta)                       # finds where every joint and the hand are right now
    x = frames[7][:3, 3]                     # pulls out the hand position from the last frame
    J = jacobian(frames, x, 7)               # calculates the hand jacobian using all 7 joints
    x_d, v_d = desired(t, A, B, duration)    # gets where the hand should be and how fast
    x_dot = v_d + K * (x_d - x)              # calculates the hand speed: path speed + pull back toward the line
    theta_dot = damped_pinv(J) @ x_dot       # turns that hand speed into joint speeds
    return theta_dot, x, x_d                 # gives back the joint speeds and the hand positions


# Avoidance controller: theta_dot = J+ x_dot + (I - J+ J) b (null-space control, Lecture 16).
def avoidance_controller(theta, t, A, B, duration, center, sphere_r, link_r):
    frames = fk(theta)                       # finds where every joint and the hand are right now
    x = frames[7][:3, 3]                     # pulls out the hand position
    J = jacobian(frames, x, 7)               # calculates the hand jacobian
    J_pinv = damped_pinv(J)                  # calculates the pseudoinverse once (used twice below)
    x_d, v_d = desired(t, A, B, duration)    # gets where the hand should be and how fast
    x_dot = v_d + K * (x_d - x)              # calculates the hand speed, same as the basic controller
    theta_dot = J_pinv @ x_dot               # turns it into joint speeds that keep the hand on the line

    b = np.zeros(7)                          # starts the push at zero for all 7 joints
    for clearance, p, link in link_distances(frames, center, sphere_r, link_r):   # goes through every arm piece
        if clearance < D_SAFE:               # checks if this piece is too close to the ball
            n = (p - center) / np.linalg.norm(p - center)   # finds the direction pointing away from the ball
            J_link = jacobian(frames, p, link)              # calculates how the joints move that closest point
            b = b + GAIN * (D_SAFE - clearance) * (J_link.T @ n)   # adds a push away from the ball, stronger when closer

    for i in range(7):                                      # goes through every joint
        if theta[i] > JOINT_UPPER[i] - MARGIN:              # checks if the joint is too close to its top limit
            b[i] = b[i] - K_LIM * (theta[i] - (JOINT_UPPER[i] - MARGIN))   # pushes it back down
        if theta[i] < JOINT_LOWER[i] + MARGIN:              # checks if the joint is too close to its bottom limit
            b[i] = b[i] + K_LIM * ((JOINT_LOWER[i] + MARGIN) - theta[i])   # pushes it back up

    N = np.eye(7) - J_pinv @ J               # builds the null space projector I - J+ J
    theta_dot = theta_dot + N @ b            # adds only the part of the push that doesn't move the hand
    return theta_dot, x, x_d                 # gives back the joint speeds and the hand positions


# Quick math-only test of both controllers (no MuJoCo)
if __name__ == "__main__":
    theta_home = np.array([0, 0, 0, -1.5708, 0, 1.5708, -0.7853])   # sets the starting pose (Panda home pose)
    A = fk(theta_home)[7][:3, 3]          # finds point A, where the hand is at the home pose
    B = A + np.array([0.0, 0.4, 0.0])     # sets point B 40 cm to the side of A
    duration = 5.0                        # sets 5 seconds to go from A to B
    dt = 0.002                            # sets the time step (2 ms)
    center = np.array([0.30, 0.22, 0.69]) # sets where the ball is
    sphere_r = 0.10                       # sets the ball radius
    link_r = 0.06                         # sets how thick the arm pieces are treated

    for mode in ["basic", "avoid"]:              # runs the basic controller, then the avoidance one
        theta = theta_home.copy()                # starts the arm at the home pose
        max_err = 0.0                            # starts the biggest error at 0
        min_clear = np.inf                       # starts the smallest clearance at a huge number
        n_steps = int((duration + 1.0) / dt)     # counts how many steps for the move plus 1 extra second
        for k in range(n_steps):                 # goes through every time step
            t = k * dt                           # calculates the current time
            if mode == "basic":
                theta_dot, x, x_d = basic_controller(theta, t, A, B, duration)
            else:
                theta_dot, x, x_d = avoidance_controller(theta, t, A, B, duration, center, sphere_r, link_r)
            max_err = max(max_err, np.linalg.norm(x_d - x))      # keeps track of the biggest tracking error
            min_clear = min(min_clear, min_clearance(fk(theta), center, sphere_r, link_r))   # keeps track of the closest the arm gets
            theta = theta + theta_dot * dt                       # moves the joints: new angle = old angle + speed x time
            theta = np.clip(theta, JOINT_LOWER, JOINT_UPPER)     # stops any joint from going past its limits
        print(mode, "| max error:", round(max_err * 1000, 2), "mm | min clearance:", round(min_clear * 1000, 1), "mm")   # prints the results in mm
