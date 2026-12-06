import numpy as np
import mujoco
from kinematics import fk, jacobian, SEGMENTS, JOINT_LOWER, JOINT_UPPER
from controllers import damped_pinv

TESTS = 100
EPS = 1e-6
rng = np.random.default_rng(0)

model = mujoco.MjModel.from_xml_path("panda_model/scene.xml")
data = mujoco.MjData(model)
names = ["link1", "link2", "link3", "link4", "link5", "link6", "link7", "hand"]

c = np.cos(-np.pi / 4)
s = np.sin(-np.pi / 4)
hand_turn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def fk_test():
    failures = 0
    worst = 0.0
    for trial in range(TESTS):
        theta = rng.uniform(JOINT_LOWER, JOINT_UPPER)
        frames = fk(theta)
        data.qpos[:7] = theta
        mujoco.mj_kinematics(model, data)
        for i in range(8):
            my_pos = frames[i][:3, 3]
            my_rot = frames[i][:3, :3]
            if names[i] == "hand":
                my_rot = my_rot @ hand_turn
            mj_pos = data.body(names[i]).xpos
            mj_rot = data.body(names[i]).xmat.reshape(3, 3)
            diff = max(np.max(np.abs(my_pos - mj_pos)), np.max(np.abs(my_rot - mj_rot)))
            worst = max(worst, diff)
            if diff > 1e-6:
                failures = failures + 1
    print("FK vs MuJoCo -> failures:", failures, "| worst difference:", worst)


def jacobian_test():
    failures = 0
    worst = 0.0
    for trial in range(TESTS):
        theta = rng.uniform(JOINT_LOWER, JOINT_UPPER)
        frames = fk(theta)
        for start, end, link in SEGMENTS:
            point = 0.5 * (frames[start][:3, 3] + frames[end][:3, 3])
            J = jacobian(frames, point, link)
            for j in range(7):
                dq = np.zeros(7)
                dq[j] = EPS
                f_plus = fk(theta + dq)
                f_minus = fk(theta - dq)
                p_plus = 0.5 * (f_plus[start][:3, 3] + f_plus[end][:3, 3])
                p_minus = 0.5 * (f_minus[start][:3, 3] + f_minus[end][:3, 3])
                num_col = (p_plus - p_minus) / (2 * EPS)
                diff = np.max(np.abs(num_col - J[:, j]))
                worst = max(worst, diff)
                if diff > 1e-5:
                    failures = failures + 1
        x = frames[7][:3, 3]
        J = jacobian(frames, x, 7)
        for j in range(7):
            dq = np.zeros(7)
            dq[j] = EPS
            num_col = (fk(theta + dq)[7][:3, 3] - fk(theta - dq)[7][:3, 3]) / (2 * EPS)
            diff = np.max(np.abs(num_col - J[:, j]))
            worst = max(worst, diff)
            if diff > 1e-5:
                failures = failures + 1
    print("Jacobians vs finite differences -> failures:", failures, "| worst difference:", worst)


def null_space_test():
    worst_exact = 0.0
    move_random = []
    move_null = []
    ranks = []
    for trial in range(TESTS):
        theta = rng.uniform(JOINT_LOWER, JOINT_UPPER)
        frames = fk(theta)
        x = frames[7][:3, 3]
        J = jacobian(frames, x, 7)

        U, sing_values, Vt = np.linalg.svd(J)
        ranks.append(np.sum(sing_values > 1e-6))

        J_pinv_exact = J.T @ np.linalg.solve(J @ J.T, np.eye(3))
        N_exact = np.eye(7) - J_pinv_exact @ J
        worst_exact = max(worst_exact, np.max(np.abs(J @ N_exact)))

        N = np.eye(7) - damped_pinv(J) @ J
        z = rng.standard_normal(7)
        dq_random = 1e-3 * z / np.linalg.norm(z)
        dq_null = 1e-3 * N @ z / np.linalg.norm(N @ z)
        move_random.append(np.linalg.norm(fk(theta + dq_random)[7][:3, 3] - x))
        move_null.append(np.linalg.norm(fk(theta + dq_null)[7][:3, 3] - x))
    print("Rank of J:", min(ranks), "to", max(ranks), "-> null space has", 7 - max(ranks), "dimensions")
    print("Null space: max |J N| (no damping) =", worst_exact)
    print("Joint nudge of 0.001 rad -> random direction moves the hand", np.mean(move_random) * 1000, "mm on average")
    print("Joint nudge of 0.001 rad -> null-space direction moves the hand", np.mean(move_null) * 1000, "mm on average")


print("Number of tests:", TESTS)
fk_test()
jacobian_test()
null_space_test()
