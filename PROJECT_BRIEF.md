# Pendulum Swing-Up + Blog Series — Project Brief

A standing-context document for a Claude project. Covers the goal, the plan, decisions
already made, the learning ladder, hardware, and the mapped reading list.

---

## 1. Context & goal

**Who / background:** Physics PhD (quantum/optomechanics), ~5 years in industry
(research data science at Aon; Staff DS at Moat Metrics, a startup that closed).
Strong at modeling, deep learning, LLM pipelines, embeddings, batch ML, and novel
algorithms. Develops in the terminal (tmux + neovim), works in Python.

**The gap this project is designed to close:** production experience to date is
*batch-flavored* (AWS Batch, scheduled retrain/inference) — not real-time serving,
monitoring/observability, or orchestration. That single operational gap has been the
recurring blocker in senior/staff interviews. This project is deliberately shaped to
build the missing muscle (real-time serving + monitoring under hard constraints) while
also being genuinely fun and feeding the blog.

**Why a control loop specifically:** it's the rare project where the career skill and
the fun aren't a tradeoff — a physical control loop *is* real-time serving and
monitoring in its purest form (fixed-frequency loop, latency budget, live telemetry,
safety monitors, failure/recovery).

**Blog voice to preserve:** existing posts each take one concept applied to the
simplest problem that captures it (e.g. grokking, VAE on a spiral, PINN for the heat
equation). This series should mirror that.

---

## 2. Blog series structure (decided)

Establish concepts in **simulation first**, then build up to the live rig. Do **not**
go straight to a live demo of two methods at once — that fuses conceptual difficulty
with hardware reality and makes failures unattributable.

- **Post 1 — Koopman autoencoder + MPC** for pendulum swing-up (in sim).
- **Post 2 — JEPA from pixels**: same problem at the pixel level, learned latent
  world model (in sim).
- **Post 3 — The real rig**: sim-to-real. The only new variable is reality; this is
  where the production/deployment/monitoring content naturally lands.

**Unifying thesis across posts 1–2:** both are "learn a latent space where control
becomes easy," differing in how much structure is imposed. Koopman bakes in linearity
by construction (interpretable; MPC becomes a convex QP). JEPA learns the latent from
pixels with almost no structure (general, but the latent isn't goal- or
action-aware). Post 2's crux: a vanilla JEPA embedding needs an action-conditioned
predictor and a way to specify "upright" when the latent has no physical coordinate.

**Learning path ≠ publishing unit.** The ladder below is how to climb without
overwhelm; how it carves into posts is a separate decision to make later, after a few
rungs, when the natural narrative breaks are visible. (Rough guess: the Koopman AE
is plausibly one post, MPC-on-the-learned-model another — mirrors the existing posts.)

---

## 3. Simulation substrate

**Gymnasium** (the maintained fork of OpenAI Gym; Gym itself is unmaintained since 2022),
environment **`Pendulum-v1`**.

- Swing-up by construction; observation is `[cos θ, sin θ, angular velocity]`.
- Use it as a **physics simulator + renderer, not for RL** — call `step(your_torque)`,
  read state to build trajectories for DMD/Koopman, feed MPC torque back the same way.
- **Images for post 2:** `render_mode="rgb_array"` returns RGB frames.
- **Bounded torque ([-2, 2]) is a feature:** swing-up requires energy pumping over
  several swings, which keeps the "can a single global linear Koopman model do swing-up
  or only stabilize?" question nontrivial.
- **Pixel gotcha (post 2):** one frame has no velocity (not Markov) — needs
  frame-stacking (`FrameStackObservation`) or a temporal predictor.
- **Ablations partly pre-built:** pixel wrappers like `AddWhiteNoise` and `ObstructView`.
- Alternative substrate worth knowing (esp. for pixel/world-model work): DeepMind
  Control Suite (`dm_control`) has a task literally named `pendulum swingup`, rendered
  via MuJoCo. Gymnasium is lighter for a from-scratch blog; default there.

---

## 4. Post 1 learning ladder (day-or-less chunks)

Each rung tests one new idea against a known-good version of everything else
(isolate-the-variable). Each ends in a visible plot or behavior.

1. **Own the sim** (~½ day). Drive `Pendulum-v1`, roll out, plot θ(t), confirm
   `rgb_array`. Done = you generated trajectories you control.
2. **LQR balance** (few hrs). Linearize about upright; `scipy.linalg.solve_continuous_are`
   for the gain; start near the top, watch it hold. Teaches the (A, B) state-space form.
3. **Energy-based swing-up + LQR catch** (~day). Pump energy to near-top, switch to
   the step-2 LQR. Full classical swing-up = momentum milestone + the baseline every
   ML result is compared against. (Zero learning so far.)
4. **DMD** (few hrs). Unforced trajectories; fit `x_{t+1} ≈ A x_t` by least squares;
   plot eigenvalues + multi-step prediction. It predicts near the bottom and *fails*
   over big swings — that failure motivates rung 5.
5. **EDMD** (few hrs–day). Same least squares on a dictionary of nonlinear features
   (polynomials, sin/cos). Prediction improves. This is the whole Koopman idea, no DL.
6. **Koopman autoencoder** (~day+). Learned encoder/decoder + learned linear K, trained
   on reconstruction + linear-prediction loss. = the VAE post's skeleton minus the
   Bayesian part. Use a **plain real K** (complex/eigenvalue parameterization deferred).
   Pick latent dimension by an empirical sweep (elbow plot).
7. **MPC** (~day+). Get linear MPC working on the *analytic* linearization first
   (convex QP via OSQP or `do-mpc`), then swap in the Koopman model. The **control
   input term enters here**. Swing-up head-to-head vs. the rung-3 baseline. Payoff
   question answered: global linear model → swing-up, or only stabilization near top?

**Deferred / explicit distractions (wave off until needed):** JEPA/pixels (post 2),
the physical rig (post 3), the control-input term (until rung 7), real-vs-complex
eigenmodes, the operator-theory literature, custom envs, GPUs/scaling. Runs on a
laptop CPU. Self-check: *if it isn't required to reach the next visible result, defer it.*

**On the "daunting math":** the operator theory is *motivation*, not what you implement
— you compute with a finite matrix and its ordinary eigendecomposition. The autonomous
Koopman AE is less demanding than the VAE post already shipped. The floor is even lower:
a DMD/EDMD-only post (no deep learning) is a legitimate, still-interesting piece if the
neural version ever feels like more energy than it's worth.

---

## 5. Hardware & two-tier architecture (for post 3)

Hardware isn't on the critical path for posts 1–2 — order it and let it ship in the
background while writing the sim posts.

**Rig:** rotary inverted (**Furuta**) pendulum. Compact, canonical swing-up, one
actuated joint, camera-friendly for the JEPA phase. **Clone a known-good build — do
not design mechanics from scratch** (the #1 project-killer). Reference builds:
`ferrolho/rotary-inverted-pendulum` (~£20 parts, 3D-printed, targets an Arduino Nano)
and `Armandpl/furuta` (learning-oriented, uses W&B for experiment tracking). Lift the
bill of materials straight from one of these. Cheap DIY kits also exist (~$100–200).

**On-hand compute:** Arduino Nano clone (ATmega328, micro-USB, CH340) + a MacBook Pro
(4 of them). Also a Raspberry Pi 3 (2015) and an Adafruit Metro (spare).

**Two-tier architecture (the point of the whole thing):**
- **Fast inner loop → Arduino Nano (MCU).** Encoder read + stabilizer + motor drive at
  hundreds of Hz to ~1 kHz. Must be bare-metal (a Pi/Mac runs a non-real-time OS →
  scheduler jitter).
- **Planner + telemetry node → MacBook Pro.** Python: Koopman model, MPC solve at a
  lower rate (tens of Hz), telemetry agent; talks to the MCU over USB-serial
  (`/dev/cu.usbserial-*` on macOS). The two-rate split (fast loop holds last plan until
  the next arrives) is the served-compute boundary; monitor solve time, serial latency,
  missed-deadline count.
- **Observability/training plane → containers.** Time-series DB + dashboards +
  experiment tracking. Note: Docker on macOS runs in a Linux VM and isn't a clean deploy
  *target* — develop containers on the Mac, then deploy to a real Linux target (a cheap
  cloud node or the freed-up Pi 3 as a k3s host) to keep an honest "ship to a cluster"
  story.

**Sensors/parts still needed:** motor + driver (a geared DC motor + TB6612FNG-class
driver is the beginner path; note geared motors add backlash), encoder(s) (contactless
magnetic AS5600 is common — sidesteps the 328's limited interrupt pins for two angles),
motor power supply, frame. Take these from the reference BOM.

**Safety watchdog (build early):** kill the motor on out-of-envelope angle/velocity,
current limit, or a stalled loop. Necessary for safety and doubles as the
circuit-breaker / health-check / kill-switch practice.

**Post 2 caveat:** a 2015 Pi 3 can't train/run a JEPA vision model; when post 2 arrives,
the vision + planning tier moves to a GPU box (a Mac or a rented instance). A
phase-2 problem — don't let it shape the phase-0 build.

---

## 6. Ablations = reusable eval infrastructure

Treat **sensor noise and latency as independent variables to sweep**, not just realism
insurance — producing degradation curves ("where does it break, which method degrades
more gracefully?").

- **Separate the noise sources** (measurement noise vs. process/model noise vs. latency);
  they degrade a controller through different mechanisms.
- **Only compare methods on shared axes** (latency, control rate). "State noise" and
  "pixel noise" aren't commensurable — compare the *shape* of each degradation curve on
  its own terms, don't overlay them as if they share units.
- **Latency is the bridge to post 3:** sweeping control-rate/actuation-delay in sim
  yields a prediction the real rig then confirms or refutes.
- The ablation harness — `(method, noise config) → run → metric → curve` — is the same
  harness across all three posts (sim and hardware runs become data sources into one
  pipeline). This is the reusable-eval-infra habit, arrived at from the pedagogy side.

---

## 7. Reading list (mapped to the ladder)

Verified citations. Pull each in **just-in-time**, when you reach the matching rung —
not up front.

**On-ramp (do first):** Steve Brunton's YouTube lectures (channel: *Eigensteve*).
Cherry-pick sub-series, not full ~40-video courses:
- *Data-Driven Dynamical Systems with Machine Learning* → **DMD Overview/Examples/Code**
  (rung 4); **Koopman Spectral Analysis Overview + Representations, Koopman Observable
  Subspaces** (rung 5); **Deep Learning to Discover Coordinates / SINDy Autoencoders**
  (rung 6 — conceptual only; his neural-Koopman-AE coverage is thin).
- *Control Bootcamp* → **state-space → controllability → LQR** (rung 2; can stop before
  the Kalman-filter tail for a fully observed sim).
- *Data-Driven Control with Machine Learning* → **MPC** and **Koopman with Control**
  videos (rung 7).
- Caveats: his code is MATLAB/Simulink — use **PyDMD** and **PySINDy** in Python for the
  actual builds. The Brunton & Kutz book *Data-Driven Science and Engineering* no longer
  has a free PDF; lectures + papers cover the same ground.

**Rung 4 (DMD):** Schmid (2010), *Dynamic mode decomposition of numerical and
experimental data*, J. Fluid Mech. 656:5–28. Tu, Rowley, Luchtenburg, Brunton & Kutz
(2014), *On dynamic mode decomposition*. (Optional book: Kutz, Brunton, Brunton &
Proctor (2016), *Dynamic Mode Decomposition*, SIAM.)

**Rung 5 (EDMD):** Williams, Kevrekidis & Rowley (2015), *A data-driven approximation of
the Koopman operator: extending dynamic mode decomposition*, J. Nonlinear Science.

**Rung 6 (Koopman autoencoder):** Otto & Rowley (2019), *Linearly-Recurrent Autoencoder
Networks for Learning Dynamics*, SIAM J. Applied Dynamical Systems 18(1):558–593
(arXiv:1712.01378) — closest to the rung-6 setup. Lusch, Kutz & Brunton (2018), *Deep
learning for universal linear embeddings of nonlinear dynamics*, Nature Communications
vol. 9 — read for the eigenvalue idea, but its auxiliary-network parameterization is the
real-vs-complex machinery being deferred, so absorb the concept and skip implementing it
in v1. Optional: Takeishi, Kawahara & Yairi (2017), *Learning Koopman Invariant Subspaces
for DMD*, NeurIPS. Code reference: **DLKoopman** (arXiv:2211.08992).

**Rung 7 (MPC):** Korda & Mezić (2018), *Linear predictors for nonlinear dynamical
systems: Koopman operator meets model predictive control*, Automatica 93:149–160
(arXiv:1611.03537). The primary reference; also where the control-input term formally
enters.

**Deferred — post 2 (JEPA / pixels), don't open yet:** LeCun (2022), *A Path Towards
Autonomous Machine Intelligence* (position paper). Assran et al. (2023), *Self-Supervised
Learning from Images with a Joint-Embedding Predictive Architecture* (I-JEPA), CVPR
(arXiv:2301.08243). Bardes et al. (2024), **V-JEPA** (arXiv:2404.08471), and especially
**V-JEPA 2** (2025) — adds robot trajectory data and latent-space planning; closest to
control-from-pixels.

**Skip for building:** the operator-theory / spectral literature. One-stop survey if
wanted (once underway, not a prerequisite): Brunton, Budišić, Kaiser & Kutz, *Modern
Koopman Theory for Dynamical Systems*, SIAM Review (arXiv:2102.12086).

---

## 8. Related (separate from this project)

`supplier-triage` — an existing private practice repo (Elixir LiveView + Python agent +
OpenAI action-contract + deterministic reducer + eval harness; uses the Claude Agent SDK).
Strengths: explicit state/action model, capability-as-safety-boundary, canonical-state
evaluation. Known gaps if ever extended: not deployed, operational telemetry not wired
(stock Phoenix `telemetry.ex`), no multi-agent routing. It's private reps, not an
interview artifact.
