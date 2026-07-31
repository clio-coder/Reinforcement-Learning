# 4. Continuous-State MDPs and Fitted Value Iteration

*CS229 reference: lecture notes "Reinforcement Learning and Control," §4.*

Real control problems have continuous states: a car is
$(x, y, \theta, \dot{x}, \dot{y}, \dot{\theta}) \in \mathbb{R}^6$; the
inverted pendulum is $(x, \dot{x}, \theta, \dot{\theta}) \in \mathbb{R}^4$.
Tabular methods no longer apply — we cannot store one number per state.

## Option 1: Discretization

Grid up the state space and treat each cell as one discrete state, then run
value iteration. Works for 1–2 (maybe 3) dimensions, but:

1. **Piecewise-constant $V$ is a poor fit.** Like fitting a staircase to a
   smooth function; a fine grid is needed for smooth value functions.
2. **Curse of dimensionality.** A grid with $k$ bins per axis in
   $\mathbb{R}^n$ has $k^n$ cells — hopeless beyond a few dimensions.

## Models and simulators

For the remaining methods we need a **model/simulator**: a black box that
takes $(s_t, a_t)$ and outputs $s_{t+1} \sim P_{s_t a_t}$. Sources:

- **Physics.** Write down the dynamics (e.g. from mechanics) and simulate.
- **Learned model.** Collect trajectories by acting (even randomly) in the
  real system, then fit e.g. a linear model

  $$s_{t+1} = A s_t + B a_t \; (+\, \varepsilon_t), \qquad \varepsilon_t \sim \mathcal{N}(0, \Sigma)$$

  by least squares:
  $\min_{A,B} \sum_i \sum_t \| s_{t+1}^{(i)} - A s_t^{(i)} - B a_t^{(i)} \|^2$.
  Nonlinear variants: fit the same way on features $\phi(s, a)$.
  A **deterministic** model omits $\varepsilon_t$; a **stochastic** one keeps
  it — stochastic models make it harder for the planner to "exploit" quirks
  of an imperfect simulator.

## Option 2: Fitted value iteration

Approximate $V(s) \approx \theta^\top \phi(s)$ with a function approximator
(CS229 uses linear regression on features $\phi(s)$), and turn value
iteration's exact table update into a **regression problem**:

1. Sample $m$ states $s^{(1)}, \dots, s^{(m)}$ from the state space.
2. Repeat:
   - For each sampled state $s^{(i)}$ and each action $a$:
     sample $s'_1, \dots, s'_k \sim P_{s^{(i)}a}$ from the simulator and set

     $$q(a) = R(s^{(i)}) + \gamma \cdot \frac{1}{k} \sum_{j=1}^{k} V(s'_j)$$

   - Set the target $y^{(i)} = \max_a q(a)$ — a sample-based estimate of the
     Bellman backup at $s^{(i)}$.
   - Fit $\theta := \arg\min_\theta \sum_i \left( \theta^\top \phi(s^{(i)}) - y^{(i)} \right)^2$.

So instead of *setting* $V(s) := (\text{backup})$ at every state, we make
$V$ *approximately equal* the backup at the sampled states and let the
function approximator generalize in between. With a deterministic simulator
$k = 1$ suffices.

At execution time, the policy is computed on the fly:

$$\pi(s) = \arg\max_a \mathbb{E}_{s' \sim P_{sa}}[V(s')]$$

approximated again by sampling from the simulator (or a single evaluation if
the model is deterministic).

**Caveats.** Unlike exact value iteration, fitted value iteration has no
general convergence guarantee — function approximation + bootstrapping +
max can diverge. In practice it often works well; failures usually trace to
a feature set that cannot represent $V^*$ even approximately.

## Checklist

- [ ] I can explain both problems with naive discretization.
- [ ] I can write the least-squares objective for fitting a linear dynamics model.
- [ ] I can state fitted value iteration precisely, including where sampling enters.
- [ ] I can explain why the greedy policy needs the model at execution time.
