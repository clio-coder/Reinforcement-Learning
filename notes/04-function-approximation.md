# 4. Continuous State Spaces and Fitted Value Iteration

Real control problems (CS229's examples: inverted pendulum, helicopter,
car) have continuous states like $s = (x, \dot{x}, \theta, \dot{\theta})$.
A table over $S$ no longer exists. CS229 covers two responses.

## Discretization

Chop each state dimension into bins and run tabular value iteration on the
resulting finite MDP.

- Works for 1–3 dimensions; simple and often underrated.
- **Curse of dimensionality**: $k$ bins per dimension in $d$ dimensions
  gives $k^d$ states — hopeless beyond small $d$.
- The piecewise-constant value estimate is a poor fit for smooth $V^*$,
  so you need fine grids exactly where the curse bites hardest.

## Models / simulators

Assume access to a **model**: a function (learned or physics-based) that
samples $s' \sim P_{sa}$. A common learned form is

$$
s_{t+1} = A s_t + B a_t + \varepsilon_t, \qquad \varepsilon_t \sim \mathcal{N}(0, \Sigma)
$$

with $A, B$ fit by linear regression on observed transitions
$(s_t, a_t, s_{t+1})$ — CS229's supervised-learning toolkit reused for
dynamics learning. Nonlinear models (kernelized regression, neural nets)
slot in the same way.

## Fitted value iteration

Approximate $V(s) \approx \theta^\top \phi(s)$ with features $\phi$, and
turn each Bellman backup into a **regression problem**:

1. Sample states $s^{(1)}, \ldots, s^{(n)}$ from the state space.
2. For each sample $s^{(i)}$ and each action $a$, use the model to draw
   next states and estimate
   $q_a(s^{(i)}) = R(s^{(i)}) + \gamma\, \mathbb{E}_{s' \sim P_{s^{(i)}a}}[V(s')]$.
3. Set targets $y^{(i)} = \max_a q_a(s^{(i)})$.
4. Fit $\theta := \arg\min_\theta \sum_i \left( \theta^\top \phi(s^{(i)}) - y^{(i)} \right)^2$
   — ordinary least squares, straight from the CS229 supervised notes.
5. Repeat from step 2 with the new $V$.

Notes:

- With a **deterministic** model one next-state sample per $(s, a)$
  suffices; stochastic models want several samples averaged.
- Unlike tabular value iteration, fitted VI has **no convergence
  guarantee** in general — the regression step is not a max-norm
  contraction. It usually behaves well with sensible features, but
  divergence is possible ("the deadly triad": bootstrapping + function
  approximation + off-policy data).
- At execution time the policy is computed on the fly:
  $\pi(s) = \arg\max_a \mathbb{E}_{s' \sim P_{sa}}[V(s')]$, again via model
  samples.

## Where this leads

Replace the linear regressor with a neural network and the max-target
regression with stochastic gradient steps on a replay buffer and you have
**DQN** — the same fitted-Q idea with engineering (target networks,
experience replay) to tame the divergence issues above. That's beyond
CS229's scope but the conceptual line is direct.

## Exercises

See [exercises/problems.md](../exercises/problems.md), problem 8.
