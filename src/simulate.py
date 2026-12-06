import sys              # brings in sys 
import time             # brings in time 
import numpy as np      # brings in numpy for the vector math
import mujoco           # brings in MuJoCo, the physics simulator
import mujoco.viewer    # brings in the MuJoCo window that shows the robot
from kinematics import fk, min_clearance, JOINT_LOWER, JOINT_UPPER     # brings in my forward kinematics, clearance and joint limits
from controllers import basic_controller, avoidance_controller          # brings in my two controllers

# ---------------- KEY: what the variables mean ----------------
# mode         : which controller runs, "basic" or "avoid"
# theta        : the 7 joint angles read from MuJoCo (rad)
# theta_dot    : the 7 joint speeds from my controller (rad/s)
# theta_target : the angles at which the motors to go to (rad)
# x            : where the hand is (x, y, z in m)
# x_d          : where the hand should be on the path
# A, B         : start and end points of the path
# t            : simulation time (s)
# duration     : time to go from A to B (s)
# clear        : gap between the arm and the ball, negative = hitting
# center       : ball center (m), sphere_r = ball radius, link_r = arm tube radius
# log_...      : lists that save the results every step
# ----------------------------------------------------------------

# ---- Picking the controller ----
if len(sys.argv) < 2 or sys.argv[1] not in ("basic", "avoid"):   # checks that "basic" or "avoid" was typed after simulate.py
    print("Usage: python src/simulate.py basic   or   python src/simulate.py avoid")   # tells the user how to run it
    sys.exit(1)                                                   # stops the program if it was typed wrong
mode = sys.argv[1]                                                # saves which controller to use

# ---- Scene settings ----
center = np.array([0.30, 0.22, 0.69])   # sets where the ball is (m)
sphere_r = 0.10                         # sets the ball radius (m)
link_r = 0.06                           # sets how thick the arm pieces are treated (m)
move = np.array([0.0, 0.4, 0.0])        # sets how far B is from A (40 cm sideways)
duration = 5.0                          # sets how long the move from A to B takes (s)

# ---- Build the MuJoCo world: Panda + ball ----
spec = mujoco.MjSpec.from_file("panda_model/scene.xml")   # loads the Panda scene (robot, floor, lights)
ball = spec.worldbody.add_geom()                          # adds a new shape to the world for the ball
ball.name = "ball"                                        # names it so we can find it later
ball.type = mujoco.mjtGeom.mjGEOM_SPHERE                  # makes it a sphere
ball.size = [sphere_r, 0, 0]                              # sets its radius
ball.pos = center.tolist()                                # puts it at the ball center
ball.rgba = [0.2, 0.5, 0.9, 0.7]                          # colors it see-through blue
ball.contype = 0                                          # turns off physical contact that way the arm can pass through it
ball.conaffinity = 0                                      # (see the basic controller hit it)
model = spec.compile()                                    # builds the final model with the ball in it
data = mujoco.MjData(model)                               # makes the data that holds the robot's state (angles, time, ...)
ball_id = model.geom("ball").id                           # gets the ball's id for color change

# ---- Start position and the path ----
mujoco.mj_resetDataKeyframe(model, data, 0)   # puts the robot in the "home" pose from panda.xml
mujoco.mj_forward(model, data)                # updates the positions for that pose
theta_home = data.qpos[:7].copy()             # saves the 7 home joint angles
A = fk(theta_home)[7][:3, 3]                  # finds point A with my forward kinematics (hand at home)
B = A + move                                  # finds point B
theta_target = theta_home.copy()              # starts the motor targets at the home pose


# This draws a line (a thin tube) from p1 to p2 in the viewer.
def add_line(scene, p1, p2, color):
    if scene.ngeom >= scene.maxgeom:      # checks if the viewer has room for more shapes
        return                            # if it's full, skip instead of crashing
    g = scene.geoms[scene.ngeom]          # grabs the next empty shape slot
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.zeros(3), np.zeros(3),
                        np.eye(3).flatten(), np.array(color, dtype=np.float32))   # sets up the shape with its color
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.005, np.array(p1, dtype=float), np.array(p2, dtype=float))   # stretches it into a 5 mm thick tube from p1 to p2
    scene.ngeom = scene.ngeom + 1         # counts the new shape


# ---- Lists to save the results ----
log_t = []       # saves the time
log_q = []       # saves the joint angles
log_x = []       # saves where the hand was
log_xd = []      # saves where the hand should have been
log_err = []     # saves the tracking error
log_clear = []   # saves the clearance to the ball
hand_points = [A.copy()]   # saves points along the hand's path to draw the red line
step = 0                   # counts the simulation steps

# ---- Open the window and run the simulation ----
with mujoco.viewer.launch_passive(model, data) as viewer:   # opens the MuJoCo window
    viewer.cam.lookat[:] = [0.35, 0.15, 0.6]   # points the camera between the arm and the ball
    viewer.cam.distance = 1.4                  # sets how far away the camera is
    viewer.cam.azimuth = 150                   # turns the camera around the robot
    viewer.cam.elevation = -20                 # tilts the camera to look down a bit
    time.sleep(2)                              # waits 2 seconds before starting so you can get ready to record
    while viewer.is_running():                 # keeps going until the window is closed
        t = data.time                          # reads the simulation time
        theta = data.qpos[:7].copy()           # reads the 7 joint angles from MuJoCo

        # Controller: only runs during the move plus 1 extra second at B
        if t <= duration + 1.0:
            if mode == "basic":                                                   # use the basic controller
                theta_dot, x, x_d = basic_controller(theta, t, A, B, duration)
            else:                                                                 # or the avoidance controller
                theta_dot, x, x_d = avoidance_controller(theta, t, A, B, duration, center, sphere_r, link_r)
            clear = min_clearance(fk(theta), center, sphere_r, link_r)           # calculate how close the arm is to the ball

            # Save this step's results
            log_t.append(t)
            log_q.append(theta)
            log_x.append(x)
            log_xd.append(x_d)
            log_err.append(np.linalg.norm(x_d - x))    # saves the distance between where the hand is and should be
            log_clear.append(clear)

            # Ball color: red when the arm is inside it, blue when it's clear
            if clear < 0:
                model.geom_rgba[ball_id] = [0.9, 0.1, 0.1, 0.8]   # turns the ball red
            else:
                model.geom_rgba[ball_id] = [0.2, 0.5, 0.9, 0.7]   # keeps the ball blue

            if step % 20 == 0:                 # every 20 steps
                hand_points.append(x.copy())   # saves the hand position for the red path line

            # Send the command to the motors
            theta_target = theta_target + theta_dot * model.opt.timestep        # turns joint speeds into new target angles (angle += speed x time)
            theta_target = np.clip(theta_target, JOINT_LOWER, JOINT_UPPER)      # keeps the targets inside the joint limits
            data.ctrl[:7] = theta_target                                        # sends the target angles to the Panda's position motors

        mujoco.mj_step(model, data)   # moves the physics forward one time step
        step = step + 1               # counts the step

        # The window is updated every 10 seconds
        if step % 10 == 0:
            viewer.user_scn.ngeom = 0                                     # clears the old lines
            add_line(viewer.user_scn, A, B, [0.1, 0.9, 0.1, 1])           # draws the desired path A to B in green
            for i in range(len(hand_points) - 1):                         # draws the actual hand path in red
                add_line(viewer.user_scn, hand_points[i], hand_points[i + 1], [0.9, 0.1, 0.1, 1])
            state = "CLEAR" if log_clear[-1] > 0 else "COLLISION"          # picks the status word
            text = f"{mode} | t = {min(t, duration + 1.0):.2f} s | clearance = {log_clear[-1] * 1000:.1f} mm | {state}"   # builds the text at the bottom
            viewer.set_texts((None, None, text, None))                     # shows the text in the window
            viewer.sync()                                                  # refreshes the window
            time.sleep(10 * model.opt.timestep)                            # pauses so it plays at real speed

# ---- After the window is closed my results are printed and saves ----
print(mode, "| max error:", round(max(log_err) * 1000, 2), "mm | min clearance:", round(min(log_clear) * 1000, 1), "mm")   # prints the biggest error and closest distance in mm
np.savez(f"results/results_{mode}.npz", t=np.array(log_t), theta=np.array(log_q), x=np.array(log_x),
         x_d=np.array(log_xd), err=np.array(log_err), clear=np.array(log_clear))   # saves everything so plots.py can use it
print("saved results/results_" + mode + ".npz")   # tells us the file was saved
