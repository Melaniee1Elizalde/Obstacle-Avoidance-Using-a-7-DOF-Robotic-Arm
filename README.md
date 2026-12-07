# Obstacle Avoidance Using a 7-DOF Robotic Arm

 The goal of my project is to make a robot arm move its hand from point A to point B along a straight line while keeping the whole arm away from an obstacle. I compare a basic controller, which only follows the path, with a null-space controller that uses the arm's extra joints to move around the obstacle without changing the hand's path. Everything (kinematics, Jacobian and controllers) is written from scratch in Python with NumPy and tested in the MuJoCo simulator.

**Homepage:** https://melaniee1elizalde.github.io/Obstacle-Avoidance-Using-a-7-DOF-Robotic-Arm/

**Code:** https://github.com/Melaniee1Elizalde/Obstacle-Avoidance-Using-a-7-DOF-Robotic-Arm

A Franka Panda arm (7 joints) moves its hand 40 cm in a straight line from **A** to **B**. A ball sits right next to the forearm.

| | Basic controller | Null-space controller (mine) |
|---|---|---|
| Control law | θ̇ = J⁺ẋ | θ̇ = J⁺ẋ + (I − J⁺J) b |
| Hand follows the line? | ✅ yes | ✅ yes |
| Arm avoids the ball? | ❌ no, hits it (−115.1 mm) | ✅ yes, stays 59.8 mm away |

All kinematics, Jacobians and controllers are written from scratch with NumPy. MuJoCo is only used to simulate and show the robot. No ROS, and no robotics library functions.

---

## Contents
1. [Demo videos](#1-demo-videos)
2. [Results](#2-results)
3. [How to run](#3-how-to-run)
4. [The setup](#4-the-setup)
5. [Basic controller and why it fails](#5-basic-controller-and-why-it-fails)
6. [Null-space controller and how it fixes it](#6-null-space-controller-and-how-it-fixes-it)
7. [The math, step by step](#7-the-math-step-by-step)
8. [Verification](#8-verification)
9. [Code structure](#9-code-structure)
10. [Parameters](#10-parameters)

---

## 1. Demo videos

**How to read the videos**
- **Green line:** desired path from A to B
- **Red line:** where the hand actually went
- **Blue ball:** the arm is clear. It turns **red** while any part of the arm is inside it.
- **Text at the top:** controller, time, clearance, and CLEAR or COLLISION

### 1.1 Basic controller (collides)

<table>
<tr>
<td align="center"><img src="media/basic_view1.gif" width="380"><br><b>Video 1:</b> wide view</td>
<td align="center"><img src="media/basic_view2.gif" width="380"><br><b>Video 2:</b> close-up view</td>
</tr>
</table>

### 1.2 Null-space controller (avoids the ball)

<table>
<tr>
<td align="center"><img src="media/avoid_view1.gif" width="380"><br><b>Video 3:</b> front view</td>
<td align="center"><img src="media/avoid_view2.gif" width="380"><br><b>Video 4:</b> top view</td>
</tr>
<tr>
<td align="center"><img src="media/avoid_view3.gif" width="380"><br><b>Video 5:</b> side view (left)</td>
<td align="center"><img src="media/avoid_view4.gif" width="380"><br><b>Video 6:</b> side view (right)</td>
</tr>
</table>

---

## 2. Results

### 2.1 Summary

| Controller | Max hand tracking error | Min arm-to-ball clearance | Outcome |
|---|---|---|---|
| Basic | 7.06 mm | −115.1 mm | ❌ collision |
| Null-space | 6.95 mm | +59.8 mm | ✅ clear |

Both controllers track the line about the same. Only the null-space controller keeps the arm away from the ball.

### 2.2 Tracking error and clearance over time

<img src="results/error_and_clearance.png" width="800">

**Figure 1.** Left: how far the hand is from the desired path. Right: the gap between the arm and the ball. Below the dashed line (0) means the arm is inside the ball.

### 2.3 Hand path

<img src="results/hand_path.png" width="450">

**Figure 2.** The hand path seen from the side: desired line (green dashes) and actual paths (red = basic, blue = null-space).

The clearance plot shows the big difference between the two controllers: the basic controller's clearance drops below zero at about 1.4 s and keeps going down to −115 mm, which means the arm went into the ball, while the null-space controller stays around 60 to 80 mm away the whole time. The tracking error is almost the same for both, therefore avoiding the ball didn't make the hand follow the line worse. Both have the same 7 mm spike at the very start because the path starts moving at full speed right away, but the real motors in MuJoCo need a split second to catch up.

---

## 3. How to run

### 3.1 What you need
- Ubuntu, or Windows 11 with WSL2 + Ubuntu
- Python 3 (tested on Ubuntu 26.04, Python 3.14, MuJoCo 4.1.0, NumPy 2.5.5, Matplotlib 3.11.2)

### 3.2 Install (one time)

**Step 1:** system tools
```bash
sudo apt update
sudo apt install -y git python3-venv
```

**Step 2:** download the project (the robot model is included)
```bash
git clone https://github.com/Melaniee1Elizalde/Obstacle-Avoidance-Using-a-7-DOF-Robotic-Arm.git
cd Obstacle-Avoidance-Using-a-7-DOF-Robotic-Arm
```

**Step 3:** Python environment and the 3 packages
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 3.3 Run (from the project folder)

| Command | What it does | What you should see |
|---|---|---|
| `python src/verify.py` | checks the math | `failures: 0` twice, and "null space has 4 dimensions" |
| `python src/controllers.py` | quick test of both controllers, no window | basic about −115 mm, avoid about +60 mm |
| `python src/simulate.py basic` | basic controller in MuJoCo | the ball turns red (collision). Close the window when the robot stops. |
| `python src/simulate.py avoid` | null-space controller in MuJoCo | the ball stays blue (clear). Close the window when the robot stops. |
| `python src/plots.py` | makes the plots | saves 2 pictures in `results/` (run both simulations first) |

### 3.4 If something goes wrong
- **`No module named mujoco`:** run `source venv/bin/activate` first.
- **No window appears (WSL):** in Windows PowerShell run `wsl --update`, then `wsl --shutdown`, and reopen Ubuntu.

---

## 4. The setup

| Item | Value |
|---|---|
| Robot | Franka Panda, 7 revolute joints (model from MuJoCo Menagerie) |
| Start pose | the "home" pose from `panda.xml` |
| Point A | hand position at the start ≈ (0.555, 0, 0.624) m |
| Point B | A + (0, 0.40, 0) m, 40 cm straight sideways |
| Path | straight line at constant speed, 5 s, then hold at B for 1 s |
| Obstacle | ball at (0.30, 0.22, 0.69) m, radius 0.10 m |
| Arm for distance checks | 5 straight pieces (upper arm, elbow, forearm, wrist, hand), each a tube of radius 0.06 m |
| Degrees of freedom | 7 joints − 3 (hand position) = **4 spare DOF** (the null space) |

At the start, the forearm is only about 6 cm from the ball, so moving the hand toward B pulls the forearm straight into it.

---

## 5. Basic controller and why it fails

**Desired path** (linear trajectory, Lecture 20):

x_d(t) = A + (t/T)(B − A),   ẋ_d = (B − A)/T = (0, 0.08, 0) m/s

**Control law** (pseudoinverse, Lecture 16):

θ̇ = J⁺ ẋ,   ẋ = ẋ_d + K (x_d − x)

- ẋ_d moves the hand along the line, and K(x_d − x) corrects any drift.
- J⁺ gives the **smallest** joint speeds that move the hand correctly.
- Nothing in this law knows where the elbow or the ball is, so the forearm goes wherever the smallest motion sends it.

**Result:** the hand tracks the line, but the arm touches the ball at about t = 1.4 s and goes 115 mm into it.

The basic controller focuses only on the hand. The pseudoinverse picks the smallest joint motion that moves the hand along the line, but it has no idea where the elbow or the ball is, therfore the forearm just swings straight into the ball even though the hand stays on the path.

---

## 6. Null-space controller and how it fixes it

**Control law** (null-space control, Lecture 16):

θ̇ = J⁺ ẋ + (I − J⁺J) b

**Why (I − J⁺J) b doesn't move the hand:**
J (I − J⁺J) b = (J − J J⁺ J) b = (J − J) b = 0, because J J⁺ = I.

**Choosing b (push away from the ball).** For every arm piece closer than d_safe to the ball:
1. find its closest point p and the direction n = (p − c)/‖p − c‖ (away from the ball)
2. the clearance changes as ḋ = nᵀ J_link θ̇, so J_linkᵀ n is the joint direction that moves the piece away fastest
3. add b += GAIN · (d_safe − d) · J_linkᵀ n, which gets stronger the closer it is

A small extra push also keeps the joints away from their limits.

**Result:** the hand follows the same line, and the arm never gets closer than 59.8 mm to the ball.

 The Panda has 7 joints but only 3 are needed to place the hand, so there are 4 extra ways the arm can move without moving the hand at all (the null space). My controller builds a push b that moves every part of the arm that gets too close away from the ball, and (I − J⁺J) filters that push so only the part that doesn't move the hand gets through. That way the elbow swings around the ball while the hand keeps following the same line.

---

## 7. The math, step by step

### 7.1 Forward kinematics (Lectures 6 and 12)
Each joint's 4×4 transformation matrix comes from the Panda's DH parameters:

T_{i−1,i} = Rot_x(α) · Trans_x(a) · Rot_z(θᵢ) · Trans_z(d)

Multiplying them gives the hand: T_hand = T₀₁ T₁₂ ··· T₆₇ T_flange

### 7.2 Jacobian (Lecture 14)
Turning joint j rotates everything after it about axis zⱼ through point oⱼ, so a point p moves with ω × r:

J[:, j] = zⱼ × (p − oⱼ)

A point on link k only moves with joints 1…k, so the other columns are 0.

### 7.3 Damped pseudoinverse (Lectures 16 and 20)
- J is 3×7, so it has no normal inverse. Minimizing ½‖θ̇‖² with J θ̇ = ẋ gives J⁺ = Jᵀ(J Jᵀ)⁻¹.
- Near a singularity det(J Jᵀ) → 0, so we use J⁺ = Jᵀ(J Jᵀ + ρ²I)⁻¹ with ρ = 0.01.

---

## 8. Verification

Output of `python src/verify.py`:
```
Number of tests: 100
FK vs MuJoCo -> failures: 0 | worst difference: 3.4865757838134503e-08
Jacobians vs finite differences -> failures: 0 | worst difference: 2.2600463167599116e-10
Rank of J: 3 to 3 -> null space has 4 dimensions
Null space: max |J N| (no damping) = 4.3007969713612605e-15
Joint nudge of 0.001 rad -> random direction moves the hand 0.3404327872826167 mm on average
Joint nudge of 0.001 rad -> null-space direction moves the hand 0.00038507696654692885 mm on average
```

| Test | What it proves |
|---|---|
| FK vs MuJoCo | my transformation matrices match MuJoCo on 100 random poses |
| Jacobian vs finite differences | each column of J matches ∂p/∂θⱼ measured by nudging the joint |
| Rank of J | J has rank 3, so the null space has 7 − 3 = 4 dimensions |
| J N ≈ 0 | null-space motion doesn't move the hand |
| Random vs null-space nudge | a null-space nudge moves the hand about 900× less |

---

## 9. Code structure

| File | What it does |
|---|---|
| `src/kinematics.py` | DH forward kinematics, Jacobian, distance between the arm and the ball |
| `src/controllers.py` | desired path, damped pseudoinverse, basic and null-space controllers |
| `src/verify.py` | tests the FK, Jacobian and null space |
| `src/simulate.py` | runs a controller in MuJoCo, draws the paths, saves the results |
| `src/plots.py` | makes the error, clearance and hand path plots |
| `panda_model/` | Panda model from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Apache 2.0) |
| `media/` | demo videos and diagrams |
| `results/` | saved data and plots |

<img src="media/code_architecture.png" width="700">

**Figure 3.** How the files connect.

<img src="media/controller_diagram.png" width="800">

**Figure 4.** Block diagram of the null-space controller. The basic controller is the same without the green part.

---

## 10. Parameters

| Name | Value | Meaning |
|---|---|---|
| `duration` | 5.0 s | time to go from A to B |
| `K` | 5.0 | how hard the hand is pulled back to the line |
| `RHO` | 0.01 | damping ρ in the pseudoinverse |
| `sphere_r` | 0.10 m | ball radius |
| `link_r` | 0.06 m | thickness of each arm piece (tube radius) |
| `D_SAFE` | 0.08 m | an arm piece closer than this gets pushed away |
| `GAIN` | 800 | how hard the arm is pushed away from the ball |
| `MARGIN` | 0.3 rad | how close a joint can get to its limit before being pushed back |
| `K_LIM` | 2.0 | how hard a joint is pushed back from its limit |
