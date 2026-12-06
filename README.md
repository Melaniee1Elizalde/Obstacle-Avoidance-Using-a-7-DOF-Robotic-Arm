# Robot Arm Obstacle Avoidance (Franka Panda + MuJoCo)

The hand of a 7-joint Franka Panda moves in a straight line from point A to point B.
A ball sits where the arm's elbow and forearm pass through.
I made two controllers:
- the **basic controller** follows the line but hits the ball with the arm
- the **avoidance controller** follows the same line and moves the elbow out of the way using the arm's null space

All the kinematics, Jacobians and controllers are written by hand with NumPy.
MuJoCo is only used to simulate and show the robot. No ROS and no robotics library functions.

**Homepage:** https://melaniee1elizalde.github.io/panda-nullspace-avoidance/

---

## Demo

| Basic controller | Avoidance controller |
|---|---|
| ![basic](videos/basic.gif) | ![avoid](videos/avoid.gif) |

- Green line: the path the hand should follow (A → B).
- Red line: the path the hand actually followed.
- The ball turns red when the arm is inside it.
- The text at the bottom shows the time, the clearance, and CLEAR or COLLISION.

---

## Results

Ball radius 0.10 m, links treated as tubes with radius 0.06 m, move time 5 s.

| Controller | Max tracking error | Min clearance |
|---|---|---|
| Basic | 7.06 mm | −115.1 mm (collision) |
| Avoidance | 6.95 mm | +59.8 mm (clear) |

![error and clearance](results/error_and_clearance.png)

![hand path](results/hand_path.png)

WRITE IN YOUR OWN WORDS: what the plots show.

---

## Files

| File | What it does |
|---|---|
| `kinematics.py` | Forward kinematics (DH), Jacobian, distance between the arm and the ball |
| `controllers.py` | Desired path, damped pseudoinverse, basic and avoidance controllers |
| `verify.py` | Checks my FK against MuJoCo and my Jacobian against finite differences |
| `simulate.py` | Runs a controller in MuJoCo, draws the paths, saves the results |
| `plots.py` | Makes the error, clearance and hand path plots |
| `panda_model/` | Panda robot model from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Apache 2.0) |
| `results/` | Saved data (`.npz`) and plots |
| `videos/` | Recordings of both controllers |

![code architecture](figures/code_architecture.png)

---

## How to run

Tested on Ubuntu 26.04 (WSL2 on Windows 11), Python 3.14, MuJoCo 4.1.0.

### 1. System packages
```bash
sudo apt update
sudo apt install -y git python3-venv
```

### 2. Get the code (the robot model is already inside)
```bash
git clone https://github.com/Melaniee1Elizalde/panda-nullspace-avoidance.git
cd panda-nullspace-avoidance
```

### 3. Python environment
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 4. Run
```bash
python verify.py              # checks FK, Jacobian and null space (should show 0 failures)
python controllers.py         # quick math-only test of both controllers (no window)
python simulate.py basic      # basic controller in the MuJoCo viewer
python simulate.py avoid      # avoidance controller in the MuJoCo viewer
python plots.py               # makes the plots from results/
```
- When the robot stops moving, close the viewer window.
- `simulate.py` then prints the max error and min clearance, and saves the data in `results/`.
- Run both `simulate.py` commands before `plots.py`.

### Troubleshooting
- **`No module named mujoco`:** the virtual environment is not on. Run `source venv/bin/activate`.
- **Viewer window doesn't open (WSL):** in Windows PowerShell run `wsl --update`, then `wsl --shutdown`, and open Ubuntu again.

---

## How it works

![controller diagram](figures/controller_diagram.png)

WRITE IN YOUR OWN WORDS, one or two sentences each:
- **Forward kinematics:**
- **Jacobian:**
- **Damped pseudoinverse:**
- **Basic controller:**
- **Avoidance controller:**

Equations:
- DH matrix per joint: `T_i = Rot_x(alpha) Trans_x(a) Rot_z(theta) Trans_z(d)`, and `T_hand = T_1 T_2 ... T_7 T_flange`
- Jacobian column: `J_v[:, j] = z_j × (p − o_j)`
- Damped pseudoinverse: `J⁺ = Jᵀ (J Jᵀ + ρ² I)⁻¹`
- Basic: `θ̇ = J⁺ (ẋ_d + K (x_d − x))`
- Avoidance: `θ̇ = J⁺ (ẋ_d + K (x_d − x)) + (I − J⁺J) b`, with `b = Σ GAIN (d_safe − d) J_linkᵀ n` (+ joint-limit push)

### Why the basic controller fails
WRITE IN YOUR OWN WORDS

### How the avoidance controller fixes it
WRITE IN YOUR OWN WORDS

### Verification (`python verify.py`)
```
Number of tests: 100
FK vs MuJoCo -> failures: 0 | worst difference: 3.4865757838134503e-08
Jacobians vs finite differences -> failures: 0 | worst difference: 2.2600463167599116e-10
Rank of J: 3 to 3 -> null space has 4 dimensions
Null space: max |J N| (no damping) = 4.3007969713612605e-15
Joint nudge of 0.001 rad -> random direction moves the hand 0.3404327872826167 mm on average
Joint nudge of 0.001 rad -> null-space direction moves the hand 0.00038507696654692885 mm on average
```

---

## The math behind the controllers (with the lecture each idea comes from)

Notation follows the lectures:
- θ: joint angles, θ̇: joint velocities
- x: hand position, ẋ = J(θ) θ̇
- J⁺: pseudoinverse, ρ: damping
- b: the arbitrary vector in the null-space term

### 0. Desired path: linear trajectory (Lecture 20, "simplest approach: linear")
- A is the hand position at the home pose, about (0.555, 0, 0.624) m. B = A + (0, 0.4, 0).

`x_d(t) = A + (t/T)(B − A)`,   `ẋ_d = (B − A)/T = (0, 0.08, 0) m/s`,   T = 5 s

- Example: at t = 2.5 s, x_d = A + (0, 0.20, 0) = (0.555, 0.20, 0.624). After t = T, x_d = B and ẋ_d = 0.

### 1. Forward kinematics: chain of transformation matrices (Lectures 6 and 12)
Like the T₀₄ = T₀₁ T₁₂ T₂₃ T₃₄ example in Lecture 12, the hand pose is a product of one homogeneous transformation matrix per joint:

`T₀,hand(θ) = T₀₁(θ₁) T₁₂(θ₂) ··· T₆₇(θ₇) T_flange`

- Each joint matrix uses the Panda's DH parameters (the 4-parameter method listed in Lecture 12):

`T_{i−1,i} = Rot_x(α) · Trans_x(a) · Rot_z(θ_i) · Trans_z(d)`

- In `kinematics.py` these are `rot_x`, `trans_x`, `rot_z` and `trans_z`, and `dh_matrix` multiplies them.
- Each T has the rotation R in its top-left 3×3 block and the position p in its right column.

### 2. Geometric Jacobian (Lecture 14)
Lecture 14 splits the geometric Jacobian into an angular part and a linear part:

`[ω; v] = [J_ω(θ); J_v(θ)] θ̇`

- **Angular part:** each column is the joint's z-axis, J_ω = [T₀₁(1:3,3) T₀₂(1:3,3) …]. In the code that's `frames[j][:3, 2]`.
- **Linear part:** J_v = ∂p/∂θ. For a revolute joint j, turning it at θ̇_j rotates everything after it about axis z_j through point o_j. A point p then moves with ω × r = (z_j θ̇_j) × (p − o_j), so column j of J_v is:

`J_v[:, j] = z_j × (p − o_j)`

- Since we only control the hand's **position**, the controller uses J_v (3×7). A point on link k is only moved by joints 1…k, so the other columns are 0.
- `verify.py` checks this column against ∂p/∂θ_j computed numerically: nudge θ_j by ±10⁻⁶ and see how far p moves. That's the same partial derivative as in the Lecture 14 toy example.

### 3. Pseudoinverse (Lecture 16) and damped pseudoinverse (Lecture 20)
- ẋ = J θ̇ with J ∈ ℝ³ˣ⁷ is under-determined, so there are infinitely many θ̇.
- Lecture 16 picks the one with the smallest ‖θ̇‖ using a Lagrange multiplier:

`min ½‖θ̇‖²  s.t.  J θ̇ = ẋ   →   θ̇ = J⁺ ẋ,   J⁺ = Jᵀ (J Jᵀ)⁻¹`   (check: J J⁺ = I)

- Near a singularity, det(J Jᵀ) → 0 and θ̇ blows up. Lecture 20 uses the damped pseudoinverse instead:

`min ½‖ẋ − J θ̇‖² + ½ρ²‖θ̇‖²   →   J⁺(θ, ρ) = Jᵀ (J Jᵀ + ρ² I)⁻¹`,   ρ = 0.01

- In the code, `np.linalg.solve` is used instead of computing the inverse directly.

### 4. Basic controller and why it fails
`θ̇ = J⁺ ẋ,   ẋ = ẋ_d + K (x_d − x)`

- ẋ_d moves the hand along the line, and K (x_d − x) corrects any error.
- J⁺ gives the smallest joint motion that moves **the hand** correctly. It has no information about the elbow or the ball.
- In this setup, the smallest motion swings the forearm straight into the ball: about 1.4 s after the start, the clearance goes negative and reaches about −115 mm.
- The hand tracking is still good, so the problem is not tracking. The basic controller only uses the minimum-norm solution and never uses the null space.

### 5. Null-space control (Lecture 16)
`θ̇ = J⁺ ẋ + (I − J⁺ J) b`

- From Lecture 16: J⁺ẋ is the joint velocity that moves the hand, and (I − J⁺J) b is an *internal* joint velocity that **does not affect** the hand.
- Proof: J (I − J⁺J) b = (J − J J⁺ J) b = (J − J) b = 0, because J J⁺ = I.
- J has rank 3, so the null space of this 7-joint arm has 7 − 3 = **4 dimensions**: 4 ways to reshape the arm while the hand stays put.

### 6. Choosing b: push every link away from the ball
- For each link segment, p is its closest point to the ball center c, n = (p − c)/‖p − c‖, and the clearance is d = ‖p − c‖ − r_ball − r_link.
- The clearance changes as:

`ḋ = nᵀ ṗ = nᵀ J_link θ̇ = (J_linkᵀ n)ᵀ θ̇`

- So J_linkᵀ n is the joint direction that increases the clearance the fastest. We use:

`b = Σ over links with d < d_safe:  GAIN · (d_safe − d) · J_linkᵀ n`   (+ a push away from joint limits)

- Every link that is too close pushes, not only the closest one.
- Because b goes through (I − J⁺J), the hand keeps following the line while the elbow moves around the ball.

### 7. Checking the math (`verify.py`)
| Test | What it shows |
|---|---|
| FK vs MuJoCo (100 random poses) | My transformation matrices give the same link and hand poses as MuJoCo |
| J_v vs finite differences | Each Jacobian column equals ∂p/∂θ_j, as in Lecture 14 |
| Rank of J | Always 3, so the null space has 4 dimensions |
| max \|J (I − J⁺J)\| without damping | About 10⁻¹⁵ (zero up to rounding), so null-space motion doesn't move the hand |
| 0.001 rad nudge, random vs null-space direction | The hand moves about 0.33 mm for a random nudge but about 0.0004 mm for a null-space nudge |

---

## Parameters

| Name | Value | Meaning |
|---|---|---|
| `duration` | 5.0 s | Time to move from A to B |
| `move` | (0, 0.4, 0) m | B = A + move (40 cm straight sideways) |
| `center` | (0.30, 0.22, 0.69) m | Ball center |
| `K` | 5.0 | Feedback gain |
| `RHO` | 0.01 | Damping ρ in the pseudoinverse |
| `sphere_r` | 0.10 m | Ball radius |
| `link_r` | 0.06 m | Link tube radius |
| `D_SAFE` | 0.08 m | YOUR WORDS |
| `GAIN` | 800 | YOUR WORDS |
| `K_LIM` | 2.0 | YOUR WORDS |
| `MARGIN` | 0.3 rad | YOUR WORDS |
