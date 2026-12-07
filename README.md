# Obstacle Avoidance Using a 7-DOF Robotic Arm

**Homepage:** https://melaniee1elizalde.github.io/Obstacle-Avoidance-Using-a-7-DOF-Robotic-Arm/

The Panda's hand has to slide 40 cm in a straight line from **A** to **B**, while a ball sits right next to its forearm.
- **Basic controller:** the hand tracks the line, but the forearm runs straight into the ball.
- **Null-space controller:** the hand tracks the same line, and the elbow swings around the ball.

| Basic controller (collision) | Null-space controller (clear) |
|---|---|
| ![basic](media/basic_view1.gif) | ![avoid](media/avoid_view1.gif) |
| ![basic](media/basic_view2.gif) | ![avoid](media/avoid_view2.gif) |

**More views of the null-space controller**

| | |
|---|---|
| ![avoid view 3](media/avoid_view3.gif) | ![avoid view 4](media/avoid_view4.gif) |

*Green: desired path A→B. Red: actual hand path. The ball turns red while the arm is inside it.*

---

## 1. Quick start

Ubuntu, or WSL2 with Ubuntu, with nothing installed except Python 3:

```bash
sudo apt update && sudo apt install -y git python3-venv
git clone https://github.com/Melaniee1Elizalde/Obstacle-Avoidance-Using-a-7-DOF-Robotic-Arm.git
cd Obstacle-Avoidance-Using-a-7-DOF-Robotic-Arm
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

```bash
python src/verify.py            # 1. check the math (FK, Jacobian, null space)
python src/controllers.py       # 2. quick test of both controllers, no window
python src/simulate.py basic    # 3. basic controller in MuJoCo (close the window when it stops)
python src/simulate.py avoid    # 4. null-space controller in MuJoCo
python src/plots.py             # 5. make the plots in results/
```

Tested on Ubuntu 26.04 (WSL2, Windows 11), Python 3.14, MuJoCo 4.1.0, NumPy 2.5.5, Matplotlib 3.11.2.

**If something goes wrong**
- `No module named mujoco`: run `source venv/bin/activate` first.
- No window appears on WSL: in Windows PowerShell run `wsl --update`, then `wsl --shutdown`, and reopen Ubuntu.

All kinematics, Jacobians and controllers are written with NumPy only. MuJoCo is used only to simulate and draw the robot. No ROS, and no robotics library functions.

---

## 2. The setup

| Item | Value |
|---|---|
| Robot | Franka Panda, 7 revolute joints (model from MuJoCo Menagerie) |
| Start pose | MuJoCo "home" keyframe |
| A | hand position at the start pose ≈ (0.555, 0, 0.624) m |
| B | A + (0, 0.40, 0) m: 40 cm straight sideways |
| Path | straight line at constant speed, T = 5 s, then hold at B for 1 s |
| Obstacle | ball, center (0.30, 0.22, 0.69) m, radius 0.10 m |
| Arm model for distance | 5 line segments (upper arm, elbow, forearm, wrist, hand), each a tube of radius 0.06 m |

At the start, the forearm is only about 6 cm from the ball. Moving the hand toward B pulls the forearm straight into it.

---

## 3. Basic controller and why it fails

**Desired path** (linear trajectory, Lecture 20):

x_d(t) = A + (t/T)(B − A),  ẋ_d = (B − A)/T = (0, 0.08, 0) m/s

**Control law** (Jacobian pseudoinverse, Lecture 16):

θ̇ = J⁺ ẋ,  ẋ = ẋ_d + K (x_d − x)

- ẋ_d pushes the hand along the line, and K(x_d − x) corrects any error.
- J⁺ is the **minimum-norm** solution: of all the joint speeds that move the hand correctly, it picks the smallest.
- That choice only looks at the hand. The elbow and forearm go wherever the smallest motion sends them, and here that's straight into the ball.

**Result:** the hand tracks well, but the clearance hits zero at about t = 1.4 s and reaches **−115 mm**.

> **In my own words:** _write 1–2 sentences on why the basic controller can't avoid the ball._

---

## 4. Null-space controller and how it fixes it

**Control law** (null-space control, Lecture 16):

θ̇ = J⁺ ẋ + (I − J⁺J) b

- (I − J⁺J) b is an internal joint motion that **does not move the hand**:
  J(I − J⁺J)b = (J − JJ⁺J)b = (J − J)b = 0, because JJ⁺ = I.
- J is 3×7 with rank 3, so there are 7 − 3 = **4 null-space directions**: ways to reshape the arm while the hand stays still.

**Choosing b: push every link away from the ball.** For each link segment:
- p is its closest point to the ball center c
- n = (p − c)/‖p − c‖ points away from the ball
- d = ‖p − c‖ − r_ball − r_link is the clearance

The clearance changes as ḋ = nᵀ J_link θ̇, so J_linkᵀ n is the joint direction that increases d the fastest. So:

b = Σ over links with d < d_safe:  GAIN · (d_safe − d) · J_linkᵀ n   (+ a small push away from joint limits)

**Result:** the same hand path, and the arm never gets closer than **+59.8 mm** to the ball.

> **In my own words:** _write 1–2 sentences on how the null space lets the arm dodge without moving the hand._

---

## 5. Results

| Controller | Max hand tracking error | Min arm–ball clearance |
|---|---|---|
| Basic | 7.06 mm | **−115.1 mm (collision)** |
| Null-space | 6.95 mm | **+59.8 mm (clear)** |

![error and clearance](results/error_and_clearance.png)
![hand path](results/hand_path.png)

> **In my own words:** _what the plots show, and why both controllers have the same ~7 mm error spike at t ≈ 0._

---

## 6. The math, step by step

**Forward kinematics** (Lectures 6 and 12). Each joint is one 4×4 matrix built from the Panda's DH parameters, and the hand is their product:

T_{i−1,i} = Rot_x(α) · Trans_x(a) · Rot_z(θ_i) · Trans_z(d),  T_hand = T₀₁ T₁₂ ··· T₆₇ T_flange

**Geometric Jacobian** (Lecture 14). Turning joint j rotates everything after it about axis z_j through point o_j, so a point p moves with ω × r:

J_v[:, j] = z_j × (p − o_j)

A point on link k is moved only by joints 1…k, so the other columns are 0.

**Damped pseudoinverse** (Lectures 16 and 20).
- Minimizing ½‖θ̇‖² subject to Jθ̇ = ẋ gives J⁺ = Jᵀ(JJᵀ)⁻¹.
- Near a singularity det(JJᵀ) → 0, so we use J⁺ = Jᵀ(JJᵀ + ρ²I)⁻¹ with ρ = 0.01.
- `np.linalg.solve` is used instead of an explicit inverse.

---

## 7. Verification (`python src/verify.py`)

```
Number of tests: 100
FK vs MuJoCo -> failures: 0 | worst difference: 3.4865757838134503e-08
Jacobians vs finite differences -> failures: 0 | worst difference: 2.2600463167599116e-10
Rank of J: 3 to 3 -> null space has 4 dimensions
Null space: max |J N| (no damping) = 4.3007969713612605e-15
Joint nudge of 0.001 rad -> random direction moves the hand 0.3404327872826167 mm on average
Joint nudge of 0.001 rad -> null-space direction moves the hand 0.00038507696654692885 mm on average
```

- **FK:** my matrices match MuJoCo's link and hand poses on 100 random poses.
- **Jacobian:** each column matches ∂p/∂θ_j measured by nudging the joint ±10⁻⁶ rad.
- **Null space:** a null-space nudge moves the hand about 900× less than a random nudge.

---

## 8. Code map

![code architecture](media/code_architecture.png)
![controller diagram](media/controller_diagram.png)

| File | Job |
|---|---|
| `src/kinematics.py` | DH forward kinematics, Jacobian of any point, arm-to-ball clearance |
| `src/controllers.py` | linear path, damped pseudoinverse, basic and null-space controllers |
| `src/verify.py` | checks FK, Jacobian and null space |
| `src/simulate.py` | runs a controller in MuJoCo, draws the paths, saves the data |
| `src/plots.py` | error, clearance and hand-path plots |
| `panda_model/` | Panda model from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Apache 2.0) |

---

## 9. Parameters

| Name | Value | Meaning |
|---|---|---|
| `duration` | 5.0 s | time to go from A to B |
| `K` | 5.0 | feedback gain on the hand position error |
| `RHO` | 0.01 | damping ρ in the pseudoinverse |
| `sphere_r`, `link_r` | 0.10 m, 0.06 m | ball radius, link tube radius |
| `D_SAFE` | 0.08 m | a link closer than this gets pushed |
| `GAIN` | 800 | strength of the push away from the ball |
| `MARGIN`, `K_LIM` | 0.3 rad, 2.0 | how close to a joint limit before pushing back, and how hard |
