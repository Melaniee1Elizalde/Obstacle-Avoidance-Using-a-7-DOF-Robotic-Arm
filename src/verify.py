import numpy as np                 # brings in numpy for the math and angles
import mujoco                      # brings in MuJoCo, only used here as the "answer key" for my forward kinematics
from kinematics import fk, jacobian, SEGMENTS, JOINT_LOWER, JOINT_UPPER   # brings in my kinematics functions to test
from controllers import damped_pinv                                       # brings in my pseudoinverse for the null space test

# ---------------- KEY: what the variables mean ----------------
# TESTS     : how many random poses each test checks
# EPS       : tiny joint nudge (rad) used for the finite differences
# theta     : random joint angles for one test
# frames    : my fk result, frames[7] is the hand
# J         : my jacobian
# num_col   : jacobian column measured by nudging a joint
# N         : null space projector I - J+ J
# failures  : how many checks didn't match (should be 0)
# worst     : the biggest difference found
# ----------------------------------------------------------------

# ---- The Test settings ----
TESTS = 100                        # sets how many random poses to test
EPS = 1e-6                         # sets how much to nudge a joint (very small)
rng = np.random.default_rng(0)     # makes a random number generator (seed 0 so the results are the same every run)

# ---- Loading the Panda in MuJoCo to compare against ----
model = mujoco.MjModel.from_xml_path("panda_model/scene.xml")   # loads the Panda model
data = mujoco.MjData(model)                                     # makes the data that holds its joint angles and positions
names = ["link1", "link2", "link3", "link4", "link5", "link6", "link7", "hand"]   # MuJoCo names for each body, in the same order as my frames

# MuJoCo's hand body is turned -45 degrees about z compared to my flange frame,
# therofore this builds that rotation to turn mine the same way before comparing
c = np.cos(-np.pi / 4)
s = np.sin(-np.pi / 4)
hand_turn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


# Test 1: checks that my forward kinematics gives the same positions and rotations as MuJoCo
def fk_test():
    failures = 0                                              # starts with no failures
    worst = 0.0                                               # starts the biggest difference at 0
    for trial in range(TESTS):                                # repeats for every random pose
        theta = rng.uniform(JOINT_LOWER, JOINT_UPPER)         # picks 7 random angles inside the joint limits
        frames = fk(theta)                                    # calculates the frames with my fk
        data.qpos[:7] = theta                                 # puts the same angles into MuJoCo
        mujoco.mj_kinematics(model, data)                     # lets MuJoCo calculate its own positions
        for i in range(8):                                    # goes through the 7 links and the hand
            my_pos = frames[i][:3, 3]                         # pulls out my position
            my_rot = frames[i][:3, :3]                        # pulls out my rotation
            if names[i] == "hand":
                my_rot = my_rot @ hand_turn                   # turns my hand frame by -45 degrees to match MuJoCo
            mj_pos = data.body(names[i]).xpos                 # gets MuJoCo's position
            mj_rot = data.body(names[i]).xmat.reshape(3, 3)   # gets MuJoCo's rotation as a 3x3
            diff = max(np.max(np.abs(my_pos - mj_pos)), np.max(np.abs(my_rot - mj_rot)))   # finds the biggest difference
            worst = max(worst, diff)                          # keeps the worst one
            if diff > 1e-6:                                   # counts it as a failure if it's off by more than 0.000001
                failures = failures + 1
    print("FK vs MuJoCo -> failures:", failures, "| worst difference:", worst)   # prints the result


# Test 2: checks my jacobian (Lecture 14, J = dp/dtheta) by nudging each joint a tiny bit
# and measuring how far the point actually moved (finite differences)
def jacobian_test():
    failures = 0
    worst = 0.0
    for trial in range(TESTS):                                # repeats for every random pose
        theta = rng.uniform(JOINT_LOWER, JOINT_UPPER)         # picks random angles
        frames = fk(theta)                                    # calculates the frames

        # checks the middle point of every arm piece
        for start, end, link in SEGMENTS:
            point = 0.5 * (frames[start][:3, 3] + frames[end][:3, 3])   # finds the middle of the piece
            J = jacobian(frames, point, link)                           # my jacobian for that point
            for j in range(7):                                          # goes through each joint
                dq = np.zeros(7)
                dq[j] = EPS                                             # nudges only joint j
                f_plus = fk(theta + dq)                                 # frames with the joint nudged forward
                f_minus = fk(theta - dq)                                # frames with the joint nudged back
                p_plus = 0.5 * (f_plus[start][:3, 3] + f_plus[end][:3, 3])     # where the middle point went
                p_minus = 0.5 * (f_minus[start][:3, 3] + f_minus[end][:3, 3])
                num_col = (p_plus - p_minus) / (2 * EPS)                # calculates how fast the point moved (change / change in angle)
                diff = np.max(np.abs(num_col - J[:, j]))                # compares it with my jacobian column
                worst = max(worst, diff)
                if diff > 1e-5:                                         # counts it as a failure if they don't match
                    failures = failures + 1

        # checks the hand the same way
        x = frames[7][:3, 3]                                  # hand position
        J = jacobian(frames, x, 7)                            # my hand jacobian
        for j in range(7):
            dq = np.zeros(7)
            dq[j] = EPS                                       # nudges joint j
            num_col = (fk(theta + dq)[7][:3, 3] - fk(theta - dq)[7][:3, 3]) / (2 * EPS)   # measures how fast the hand moved
            diff = np.max(np.abs(num_col - J[:, j]))          # compares with my jacobian column
            worst = max(worst, diff)
            if diff > 1e-5:
                failures = failures + 1
    print("Jacobians vs finite differences -> failures:", failures, "| worst difference:", worst)   # prints the result


# Test 3: checks the null space idea (Lecture 16), that moving in the null space doesn't move the hand
def null_space_test():
    worst_exact = 0.0       # biggest value of J N found
    move_random = []        # how far the hand moves for a random joint nudge
    move_null = []          # how far the hand moves for a null space joint nudge
    ranks = []              # the rank of J for each pose
    for trial in range(TESTS):
        theta = rng.uniform(JOINT_LOWER, JOINT_UPPER)    # picks random angles
        frames = fk(theta)
        x = frames[7][:3, 3]                             # hand position
        J = jacobian(frames, x, 7)                       # hand jacobian

        # rank of J: counts the singular values that aren't zero
        U, sing_values, Vt = np.linalg.svd(J)
        ranks.append(np.sum(sing_values > 1e-6))

        # exact pseudoinverse (no damping), J N should be 0
        J_pinv_exact = J.T @ np.linalg.solve(J @ J.T, np.eye(3))    # J+ = J^T (J J^T)^-1
        N_exact = np.eye(7) - J_pinv_exact @ J                      # null space projector
        worst_exact = max(worst_exact, np.max(np.abs(J @ N_exact))) # keeps the biggest value of J N

        # compares a random nudge with a null space nudge, both 0.001 rad in size
        N = np.eye(7) - damped_pinv(J) @ J                          # the same null space the controller uses
        z = rng.standard_normal(7)                                  # a random joint direction
        dq_random = 1e-3 * z / np.linalg.norm(z)                    # random nudge
        dq_null = 1e-3 * N @ z / np.linalg.norm(N @ z)              # same nudge but filtered through the null space
        move_random.append(np.linalg.norm(fk(theta + dq_random)[7][:3, 3] - x))   # how far the hand moved (random)
        move_null.append(np.linalg.norm(fk(theta + dq_null)[7][:3, 3] - x))       # how far the hand moved (null space)
    print("Rank of J:", min(ranks), "to", max(ranks), "-> null space has", 7 - max(ranks), "dimensions")    # 7 joints - rank 3 = 4
    print("Null space: max |J N| (no damping) =", worst_exact)                                              # should be about 0
    print("Joint nudge of 0.001 rad -> random direction moves the hand", np.mean(move_random) * 1000, "mm on average")
    print("Joint nudge of 0.001 rad -> null-space direction moves the hand", np.mean(move_null) * 1000, "mm on average")


# ---- Run all the tests ----
print("Number of tests:", TESTS)   # prints how many poses are tested
fk_test()                          # runs test 1
jacobian_test()                    # runs test 2
null_space_test()                  # runs test 3
