# 3. Model-Free Learning

Notes 1–2 assumed we either know the model $(P_{sa}, R)$ or estimate it
explicitly. Model-free methods skip the model and learn value functions
directly from experience. (CS229 focuses on model-based planning and policy
search; this note fills the gap between them with the standard tabular
algorithms, following Sutton & Barto.)

## 3.1 Monte Carlo value estimation

$V^\pi(s)$ is an expectation of the return from $s$, so we can estimate it
by averaging sampled returns: run episodes under $\pi$, and for each visit
to $s$ record $G_t = \sum_{k \ge 0} \gamma^k r_{t+k}$, then average.

- Unbiased, but **high variance** (a return sums many random rewards), and
  requires episodes to terminate before updating.

## 3.2 Temporal-difference learning: TD(0)

Instead of waiting for the true return, bootstrap on the current estimate:

$$V(s_t) \leftarrow V(s_t) + \alpha \underbrace{\big[r_t + \gamma V(s_{t+1})
- V(s_t)\big]}_{\text{TD error } \delta_t}.$$

The target $r_t + \gamma V(s_{t+1})$ is a *biased* but much lower-variance
sample of the Bellman backup. TD(0) updates online, after every step.

The bias/variance trade between MC and TD is the same trade that runs
through all of machine learning; TD usually wins in practice.

## 3.3 Q-learning

To *control* (not just evaluate) without a model, learn $Q^*$ directly.
After observing transition $(s, a, r, s')$:

$$Q(s,a) \leftarrow Q(s,a) + \alpha \big[r + \gamma \max_{a'} Q(s', a')
- Q(s,a)\big].$$

Key properties:

- **Off-policy**: the max over $a'$ backs up the *greedy* target regardless
  of which (possibly exploratory) action the agent actually takes next. So
  Q-learning converges to $Q^*$ while following any sufficiently exploratory
  behavior policy.
- Convergence (Watkins & Dayan): guaranteed for tabular Q-learning if every
  state–action pair is visited infinitely often and the step sizes satisfy
  the Robbins–Monro conditions $\sum_t \alpha_t = \infty$,
  $\sum_t \alpha_t^2 < \infty$.
- Contrast with **SARSA** (on-policy), which uses the actually-taken next
  action: $r + \gamma Q(s', a')$. SARSA learns the value of the
  exploration-including policy; Q-learning learns the value of the greedy
  one.

## 3.4 Exploration

A greedy learner can lock onto a suboptimal action forever. Standard fixes:

- **ε-greedy**: with probability ε take a uniformly random action, else the
  greedy one. Decay ε over time (e.g. $\epsilon_t = 1/t$ or exponential
  decay to a floor).
- **Optimistic initialization**: initialize $Q$ high so every action looks
  worth trying until proven otherwise.
- **Boltzmann/softmax** action selection: sample
  $a \sim \mathrm{softmax}(Q(s,\cdot)/\tau)$ with temperature $\tau$.

The tension between exploiting current knowledge and exploring to improve it
is fundamental — no policy that stops exploring can guarantee optimality in
an unknown MDP.

## 3.5 Where this breaks

Tabular methods need one cell per (state, action). For continuous or huge
state spaces we must generalize across states with function approximation —
which is exactly where CS229 picks up again with fitted value iteration
(note 4) and policy search (note 6).
