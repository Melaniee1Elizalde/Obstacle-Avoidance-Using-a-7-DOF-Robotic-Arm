import numpy as np
from kinematics import fk, jacobian, link_distances, min_clearance, JOINT_LOWER, JOINT_UPPER

K = 5.0
RHO = 0.01

D_SAFE = 0.08
GAIN = 800.0
K_LIM = 2.0
MARGIN = 0.3


def desired(t, A, B, duration):
    if t < duration:
        x_d = A + (t / duration) * (B - A)
        v_d = (B - A) / duration
    else:
        x_d = B
        v_d = np.zeros(3)
    return x_d, v_d


def damped_pinv(J):
    M = J @ J.T + RHO**2 * np.eye(3)
    X = np.linalg.solve(M, J)
    return X.T


def basic_controller(theta, t, A, B, duration):
    frames = fk(theta)
    x = frames[7][:3, 3]
    J = jacobian(frames, x, 7)
    x_d, v_d = desired(t, A, B, duration)
    x_dot = v_d + K * (x_d - x)
    theta_dot = damped_pinv(J) @ x_dot
    return theta_dot, x, x_d


def avoidance_controller(theta, t, A, B, duration, center, sphere_r, link_r):
    frames = fk(theta)
    x = frames[7][:3, 3]
    J = jacobian(frames, x, 7)
    J_pinv = damped_pinv(J)
    x_d, v_d = desired(t, A, B, duration)
    x_dot = v_d + K * (x_d - x)
    theta_dot = J_pinv @ x_dot

    b = np.zeros(7)
    for clearance, p, link in link_distances(frames, center, sphere_r, link_r):
        if clearance < D_SAFE:
            n = (p - center) / np.linalg.norm(p - center)
            J_link = jacobian(frames, p, link)
            b = b + GAIN * (D_SAFE - clearance) * (J_link.T @ n)

    for i in range(7):
        if theta[i] > JOINT_UPPER[i] - MARGIN:
            b[i] = b[i] - K_LIM * (theta[i] - (JOINT_UPPER[i] - MARGIN))
        if theta[i] < JOINT_LOWER[i] + MARGIN:
            b[i] = b[i] + K_LIM * ((JOINT_LOWER[i] + MARGIN) - theta[i])

    N = np.eye(7) - J_pinv @ J
    theta_dot = theta_dot + N @ b
    return theta_dot, x, x_d


if __name__ == "__main__":
    theta_home = np.array([0, 0, 0, -1.5708, 0, 1.5708, -0.7853])
    A = fk(theta_home)[7][:3, 3]
    B = A + np.array([0.0, 0.4, 0.0])
    duration = 5.0
    dt = 0.002
    center = np.array([0.30, 0.22, 0.69])
    sphere_r = 0.10
    link_r = 0.06

    for mode in ["basic", "avoid"]:
        theta = theta_home.copy()
        max_err = 0.0
        min_clear = np.inf
        n_steps = int((duration + 1.0) / dt)
        for k in range(n_steps):
            t = k * dt
            if mode == "basic":
                theta_dot, x, x_d = basic_controller(theta, t, A, B, duration)
            else:
                theta_dot, x, x_d = avoidance_controller(theta, t, A, B, duration, center, sphere_r, link_r)
            max_err = max(max_err, np.linalg.norm(x_d - x))
            min_clear = min(min_clear, min_clearance(fk(theta), center, sphere_r, link_r))
            theta = theta + theta_dot * dt
            theta = np.clip(theta, JOINT_LOWER, JOINT_UPPER)
        print(mode, "| max error:", round(max_err * 1000, 2), "mm | min clearance:", round(min_clear * 1000, 1), "mm")
