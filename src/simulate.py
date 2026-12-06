import sys
import time
import numpy as np
import mujoco
import mujoco.viewer
from kinematics import fk, min_clearance, JOINT_LOWER, JOINT_UPPER
from controllers import basic_controller, avoidance_controller

if len(sys.argv) < 2 or sys.argv[1] not in ("basic", "avoid"):
    print("Usage: python simulate.py basic   or   python simulate.py avoid")
    sys.exit(1)
mode = sys.argv[1]

center = np.array([0.30, 0.22, 0.69])
sphere_r = 0.10
link_r = 0.06
move = np.array([0.0, 0.4, 0.0])
duration = 5.0

spec = mujoco.MjSpec.from_file("panda_model/scene.xml")
ball = spec.worldbody.add_geom()
ball.name = "ball"
ball.type = mujoco.mjtGeom.mjGEOM_SPHERE
ball.size = [sphere_r, 0, 0]
ball.pos = center.tolist()
ball.rgba = [0.2, 0.5, 0.9, 0.7]
ball.contype = 0
ball.conaffinity = 0
model = spec.compile()
data = mujoco.MjData(model)
ball_id = model.geom("ball").id

mujoco.mj_resetDataKeyframe(model, data, 0)
mujoco.mj_forward(model, data)
theta_home = data.qpos[:7].copy()
A = fk(theta_home)[7][:3, 3]
B = A + move
theta_target = theta_home.copy()


def add_line(scene, p1, p2, color):
    if scene.ngeom >= scene.maxgeom:
        return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.zeros(3), np.zeros(3),
                        np.eye(3).flatten(), np.array(color, dtype=np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.005, np.array(p1, dtype=float), np.array(p2, dtype=float))
    scene.ngeom = scene.ngeom + 1


log_t = []
log_q = []
log_x = []
log_xd = []
log_err = []
log_clear = []
hand_points = [A.copy()]
step = 0

with mujoco.viewer.launch_passive(model, data) as viewer:
    viewer.cam.lookat[:] = [0.35, 0.15, 0.6]
    viewer.cam.distance = 1.4
    viewer.cam.azimuth = 150
    viewer.cam.elevation = -20
    time.sleep(2)
    while viewer.is_running():
        t = data.time
        theta = data.qpos[:7].copy()

        if t <= duration + 1.0:
            if mode == "basic":
                theta_dot, x, x_d = basic_controller(theta, t, A, B, duration)
            else:
                theta_dot, x, x_d = avoidance_controller(theta, t, A, B, duration, center, sphere_r, link_r)
            clear = min_clearance(fk(theta), center, sphere_r, link_r)

            log_t.append(t)
            log_q.append(theta)
            log_x.append(x)
            log_xd.append(x_d)
            log_err.append(np.linalg.norm(x_d - x))
            log_clear.append(clear)

            if clear < 0:
                model.geom_rgba[ball_id] = [0.9, 0.1, 0.1, 0.8]
            else:
                model.geom_rgba[ball_id] = [0.2, 0.5, 0.9, 0.7]

            if step % 20 == 0:
                hand_points.append(x.copy())

            theta_target = theta_target + theta_dot * model.opt.timestep
            theta_target = np.clip(theta_target, JOINT_LOWER, JOINT_UPPER)
            data.ctrl[:7] = theta_target

        mujoco.mj_step(model, data)
        step = step + 1

        if step % 10 == 0:
            viewer.user_scn.ngeom = 0
            add_line(viewer.user_scn, A, B, [0.1, 0.9, 0.1, 1])
            for i in range(len(hand_points) - 1):
                add_line(viewer.user_scn, hand_points[i], hand_points[i + 1], [0.9, 0.1, 0.1, 1])
            state = "CLEAR" if log_clear[-1] > 0 else "COLLISION"
            text = f"{mode} | t = {min(t, duration + 1.0):.2f} s | clearance = {log_clear[-1] * 1000:.1f} mm | {state}"
            viewer.set_texts((None, None, text, None))
            viewer.sync()
            time.sleep(10 * model.opt.timestep)

print(mode, "| max error:", round(max(log_err) * 1000, 2), "mm | min clearance:", round(min(log_clear) * 1000, 1), "mm")
np.savez(f"results/results_{mode}.npz", t=np.array(log_t), theta=np.array(log_q), x=np.array(log_x),
         x_d=np.array(log_xd), err=np.array(log_err), clear=np.array(log_clear))
print("saved results/results_" + mode + ".npz")
