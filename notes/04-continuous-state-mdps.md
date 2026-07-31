# 4. Continuous-State MDPs

Real control problems have continuous states: a car is
$(x, y, \theta, \dot x, \dot y, \dot\theta) \in \mathbb{R}^6$, an inverted
pendulum $(x, \dot x, \theta, \dot\theta) \in \mathbb{R}^4$. The tabular
algorithms of note 2 no longer apply directly.

## 4.1 Discretization

The obvious move: grid up the state space, treat each cell as one discrete
state, and run value iteration on the resulting finite MDP.

When it works: low-dimensional problems (1–3 dims, sometimes up to ~6 with
very careful, uneven gridding).

Why it fails in general:

1. **Naive representation of $V$.** Discretization approximates $V^*$ with a
   piecewise-constant function. Like fitting a staircase to a smooth curve,
   it needs very fine cells to be accurate and gives no generalization
   across nearby states.
2. **Curse of dimensionality.** A grid with $k$ values per dimension in
   $\mathbb{R}^d$ has $k^d$ cells. At $k = 100$, $d = 6$: $10^{12}$ states.

## 4.2 Models and simulators

Fitted value iteration assumes a **model/simulator**: a black box that takes
$(s_t, a_t)$ and outputs $s_{t+1} \sim P_{s_t a_t}$. Sources:

- **Physics**: derive the dynamics and integrate them numerically.
- **Learned model**: run trials, collect $(s_t, a_t, s_{t+1})$ tuples, and
  fit e.g. a linear model
  $$s_{t+1} = A s_t + B a_t \; (+\, \epsilon_t), \qquad
  \min_{A,B} \sum_t \|s_{t+1} - A s_t - B a_t\|^2,$$
  or a nonlinear regression (features of $s_t, a_t$, or a neural net).
  The model can be used **deterministically** ($s_{t+1} = As_t + Ba_t$) or
  **stochastically** ($+\epsilon_t$, $\epsilon_t \sim \mathcal N(0,
  \Sigma)$). A deterministic simulator is often preferred during learning —
  it reduces the variance of everything downstream.

## 4.3 Fitted value iteration

Idea: value iteration's backup
$V(s) \leftarrow R(s) + \gamma \max_a \mathbb{E}_{s' \sim P_{sa}}[V(s')]$
can't be applied at *every* $s \in \mathbb{R}^d$ — so apply it at a finite
sample of states and **fit a function approximator** to the results,
treating the backup values as regression targets.

Algorithm (with linear-in-features approximation
$V(s) = \theta^\top \phi(s)$):

1. Sample $m$ states $s^{(1)}, \dots, s^{(m)}$ from the region of interest.
2. Initialize $\theta := 0$.
3. Repeat:
   - For each sampled state $s^{(i)}$ and each action $a$:
     sample $s'_1, \dots, s'_k \sim P_{s^{(i)}a}$ from the simulator and set
     $$q(a) = R(s^{(i)}) + \frac{\gamma}{k} \sum_{j=1}^{k} V(s'_j).$$
   - Set the target $y^{(i)} = \max_a q(a)$.
   - Refit: $\theta := \arg\min_\theta \frac{1}{2}\sum_i
     (\theta^\top \phi(s^{(i)}) - y^{(i)})^2$ — ordinary least squares.

With a deterministic simulator, $k = 1$ suffices.

Executing the resulting policy at runtime, at each state pick
$$\pi(s) = \arg\max_a \mathbb{E}_{s' \sim P_{sa}}[V(s')]$$
using the simulator again (one lookahead per action; with a deterministic
model, one evaluation per action).

## 4.4 What can go wrong

- Unlike exact value iteration, fitted VI has **no general convergence
  guarantee** — the projection onto the function class can break the
  contraction. In practice it usually behaves well with sensible features.
- The state sampling distribution matters: sample where the good policies
  actually go (often iterated: run current policy, resample, refit).
- Choice of features $\phi$ is the usual supervised-learning craft; for the
  inverted pendulum, low-order polynomials in the state work.

## 4.5 Takeaway

Fitted value iteration converts planning into a sequence of regression
problems. Everything we know about supervised learning — features,
regularization, model selection — transfers to the RL setting through this
reduction.
