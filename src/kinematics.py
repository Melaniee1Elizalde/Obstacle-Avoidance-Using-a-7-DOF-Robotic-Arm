# numpy does the matrix and vector math
import numpy as np

# ---------------- KEY: what the variables mean ----------------
# a, d, alpha : DH numbers for each joint
# theta       : joint angle
# T           : 4x4 matrix (rotation + position)
# frames      : T for every joint, frames[7] is the hand
# ----------------------------------------------------------------

# Franka Panda DH table (from Franka's docs), rows are the joints, columns are [a, d, alpha].
# Theta is not used here because it's the moving joint angle, not a fixed link geometry parameter,
# the live joint angles are passed during kinematics instead of hardcoding them.

DH = np.array([
    [0.0,     0.333,  0.0],          # joint 1, the shoulder is 0.333 m above the base (base rotation)
    [0.0,     0.0,   -np.pi / 2],    # joint 2, same place as joint 1 but the axis is turned sideways (shoulder)
    [0.0,     0.316,  np.pi / 2],    # joint 3, the upper arm is 0.316 m long (upper arm)
    [0.0825,  0.0,    np.pi / 2],    # joint 4, the elbow is offset 8.25 cm (elbow)
    [-0.0825, 0.384, -np.pi / 2],    # joint 5, steps back the 8.25 cm and runs down the 0.384 m forearm (forearm)
    [0.0,     0.0,    np.pi / 2],    # joint 6, same place as joint 5 but turned (wrist bend)
    [0.088,   0.0,    np.pi / 2],    # joint 7, the wrist is offset 8.8 cm (spins the hand)
])

# the flange is where the gripper bolts on and it's 0.107 m past joint 7
# this is the "hand" point that I want to follow the path
FLANGE = 0.107

# Joint limits (rad) from panda.xml, so the controller never asks for an impossible angle.
# Joint 4 is all negative because the elbow only bends one way, and joint 6 is mostly positive.
JOINT_LOWER = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
JOINT_UPPER = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])

# the arm is split into 5 straight pieces (start frame, end frame, link number)
# they are used to check how close the arm is to the ball
SEGMENTS = [(1, 2, 2), (2, 3, 3), (3, 4, 4), (5, 6, 6), (6, 7, 7)]

# Builds a 4x4 matrix that spins around x by alpha, the rotations and moves can be combined in one matrix multiply.
def rot_x(alpha):
    c = np.cos(alpha)
    s = np.sin(alpha)
    return np.array([
        [1, 0, 0, 0],
        [0, c, -s, 0],
        [0, s, c, 0],
        [0, 0, 0, 1],
    ])

# Builds a 4x4 matrix that shifts along x by the offset a.
def trans_x(a):
    T = np.eye(4)    # start with no move
    T[0, 3] = a      # put a in the x position spot
    return T

# Builds a 4x4 matrix that spins around z by the joint angle theta.
def rot_z(theta):
    c = np.cos(theta)
    s = np.sin(theta)
    return np.array([
        [c, -s, 0, 0],
        [s, c, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ])

# Builds a 4x4 matrix that shifts along z by the offset d.
def trans_z(d):
    T = np.eye(4)   # start with no move
    T[2, 3] = d     # put d in the z position spot
    return T

# Puts the four basic x/z moves together into one joint's matrix (the order matters).
def dh_matrix(a, d, alpha, theta):
    return rot_x(alpha) @ trans_x(a) @ rot_z(theta) @ trans_z(d)

# Forward kinematics: multiplies the 7 joint matrices in order (T01 T12 ... T67), like in Lecture 12,
# that way we know where every joint is and where the hand ends up.
def fk(theta):
    T = np.eye(4)                                  # start at the base, nothing moved yet
    frames = []                                    # this list keeps every joint's frame
    for i in range(7):                             # one loop for each of the 7 joints
        a = DH[i, 0]                               # read this joint's row from the DH table
        d = DH[i, 1]
        alpha = DH[i, 2]
        T = T @ dh_matrix(a, d, alpha, theta[i])   # stack this joint onto the chain so far
        frames.append(T)                           # save where this joint is
    T_hand = T @ dh_matrix(0, FLANGE, 0, 0)        # the hand has no motor, it's just 0.107 m past joint 7
    frames.append(T_hand)                          # frames[7] is the hand
    return frames

# Jacobian of a point: tells how fast that point moves when each joint turns (Lecture 14).
# n is how many joints can move the point, the joints after it can't move it so their columns stay 0.
def jacobian(frames, point, n):
    J = np.zeros((3, 7))                   # 3 rows (x, y, z speed), 7 columns (one per joint)
    for j in range(n):
        z = frames[j][:3, 2]               # the axis this joint spins around
        o = frames[j][:3, 3]               # where this joint is
        J[:, j] = np.cross(z, point - o)   # spinning about z moves the point by z x (point - joint), this is w x r
    return J

# Finds the spot on an arm piece (from a to b) that is closest to the ball center c.
def closest_point(a, b, c):
    ab = b - a                             # arrow along the arm piece
    length_sq = np.dot(ab, ab)             # the piece's length squared
    if length_sq < 1e-9:                   # if the piece has no length, just use a so we don't divide by 0
        return a
    s = np.dot(c - a, ab) / length_sq      # how far along the piece the ball is (0 = at a, 1 = at b)
    s = max(0.0, min(1.0, s))              # if s was 1.3 the point would be past the end, so keep it between 0 and 1
    return a + s * ab

# Goes through every arm piece and finds how close it is to the ball.
# clearance = distance to the center - ball radius - link radius, so a negative clearance means it's hitting.
def link_distances(frames, center, sphere_r, link_r):
    results = []
    for start, end, link in SEGMENTS:
        a = frames[start][:3, 3]           # where the piece starts
        b = frames[end][:3, 3]             # where the piece ends
        p = closest_point(a, b, center)    # closest spot on this piece to the ball
        clearance = np.linalg.norm(p - center) - sphere_r - link_r
        results.append((clearance, p, link))   # save it so the controller can push this piece away
    return results

# Gives the smallest clearance of the whole arm, this is the number shown in the plots.
def min_clearance(frames, center, sphere_r, link_r):
    smallest = np.inf                      # start with a huge number so any real clearance is smaller
    for clearance, p, link in link_distances(frames, center, sphere_r, link_r):
        if clearance < smallest:           # keep the closest one
            smallest = clearance
    return smallest
