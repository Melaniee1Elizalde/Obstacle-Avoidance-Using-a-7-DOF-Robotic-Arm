import numpy as np

DH = np.array([
    [0.0,     0.333,  0.0],
    [0.0,     0.0,   -np.pi / 2],
    [0.0,     0.316,  np.pi / 2],
    [0.0825,  0.0,    np.pi / 2],
    [-0.0825, 0.384, -np.pi / 2],
    [0.0,     0.0,    np.pi / 2],
    [0.088,   0.0,    np.pi / 2],
])
FLANGE = 0.107

JOINT_LOWER = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
JOINT_UPPER = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])

SEGMENTS = [(1, 2, 2), (2, 3, 3), (3, 4, 4), (5, 6, 6), (6, 7, 7)]


def rot_x(alpha):
    c = np.cos(alpha)
    s = np.sin(alpha)
    return np.array([
        [1, 0, 0, 0],
        [0, c, -s, 0],
        [0, s, c, 0],
        [0, 0, 0, 1],
    ])


def trans_x(a):
    T = np.eye(4)
    T[0, 3] = a
    return T


def rot_z(theta):
    c = np.cos(theta)
    s = np.sin(theta)
    return np.array([
        [c, -s, 0, 0],
        [s, c, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ])


def trans_z(d):
    T = np.eye(4)
    T[2, 3] = d
    return T


def dh_matrix(a, d, alpha, theta):
    return rot_x(alpha) @ trans_x(a) @ rot_z(theta) @ trans_z(d)


def fk(theta):
    T = np.eye(4)
    frames = []
    for i in range(7):
        a = DH[i, 0]
        d = DH[i, 1]
        alpha = DH[i, 2]
        T = T @ dh_matrix(a, d, alpha, theta[i])
        frames.append(T)
    T_hand = T @ dh_matrix(0, FLANGE, 0, 0)
    frames.append(T_hand)
    return frames


def jacobian(frames, point, n):
    J = np.zeros((3, 7))
    for j in range(n):
        z = frames[j][:3, 2]
        o = frames[j][:3, 3]
        J[:, j] = np.cross(z, point - o)
    return J


def closest_point(a, b, c):
    ab = b - a
    length_sq = np.dot(ab, ab)
    if length_sq < 1e-9:
        return a
    s = np.dot(c - a, ab) / length_sq
    s = max(0.0, min(1.0, s))
    return a + s * ab


def link_distances(frames, center, sphere_r, link_r):
    results = []
    for start, end, link in SEGMENTS:
        a = frames[start][:3, 3]
        b = frames[end][:3, 3]
        p = closest_point(a, b, center)
        clearance = np.linalg.norm(p - center) - sphere_r - link_r
        results.append((clearance, p, link))
    return results


def min_clearance(frames, center, sphere_r, link_r):
    smallest = np.inf
    for clearance, p, link in link_distances(frames, center, sphere_r, link_r):
        if clearance < smallest:
            smallest = clearance
    return smallest
