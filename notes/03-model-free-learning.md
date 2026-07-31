# 3. Model-Free Learning: Monte Carlo, TD, SARSA, Q-Learning

Dynamic programming assumed we could enumerate $P_{sa}$. In most problems we
can only *sample* the environment: from state $s$, take action $a$, observe
reward $r$ and next state $s'$. This chapter estimates value functions from
those samples.

## Monte Carlo estimation

Run an episode to termination, compute the observed return
$G_t = r_t + \gamma r_{t+1} + \gamma^2 r_{t+2} + \cdots$ from each visited
state, and average:

$$
V(s_t) := V(s_t) + \alpha\, (G_t - V(s_t))
$$

Unbiased, but high variance, and you must wait for the episode to end
before updating.

## Temporal-difference learning: TD(0)

Bootstrap instead: use the current estimate of the next state's value in
place of the rest of the return.

$$
V(s_t) := V(s_t) + \alpha \underbrace{\left( r_t + \gamma V(s_{t+1}) - V(s_t) \right)}_{\text{TD error } \delta_t}
$$

- Target $r_t + \gamma V(s_{t+1})$ is a *sampled, bootstrapped* version of
  the Bellman backup.
- Lower variance than Monte Carlo (one reward instead of a whole return),
  but biased while $V$ is wrong.
- Updates online, every step.

## Control: learning Q, not V

To *act* without a model we need $Q(s, a)$ (a learned $V$ alone can't pick
actions without $P_{sa}$). Two classic algorithms, differing only in their
target:

**SARSA (on-policy)** — named for the tuple $(s, a, r, s', a')$ it uses:

$$
Q(s, a) := Q(s, a) + \alpha \left( r + \gamma\, Q(s', a') - Q(s, a) \right)
$$

where $a'$ is the action the *behavior policy actually takes* next.
SARSA evaluates the policy it is following (including its exploration).

**Q-learning (off-policy)** — bootstrap off the *greedy* action instead:

$$
Q(s, a) := Q(s, a) + \alpha \left( r + \gamma \max_{a'} Q(s', a') - Q(s, a) \right)
$$

Q-learning learns $Q^*$ directly, regardless of how the data was collected
(as long as everything keeps getting visited).

**The classic behavioral difference** (Sutton & Barto's "cliff walk", and
visible in our Gridworld near the $-1$ pit): while exploring with
$\varepsilon$-greedy, Q-learning learns the optimal-but-risky path (it
assumes greedy behavior later), while SARSA learns a safer path that
accounts for its own occasional exploratory blunders.

## Exploration: $\varepsilon$-greedy

With probability $\varepsilon$ act uniformly at random, otherwise act
greedily w.r.t. current $Q$. Convergence of tabular Q-learning to $Q^*$
requires (i) every $(s,a)$ visited infinitely often, and (ii) step sizes
satisfying the Robbins–Monro conditions
$\sum_t \alpha_t = \infty$, $\sum_t \alpha_t^2 < \infty$
(e.g. $\alpha_t = 1/t$; in practice a small constant $\alpha$ is common
and tracks nonstationarity). It is standard to decay $\varepsilon$ over
training: explore early, exploit late.

## Implementation notes (`src/q_learning.py`)

- Terminal states have $Q(\text{terminal}, \cdot) = 0$; the target for a
  transition *into* a terminal state is just $r$.
- The script trains both SARSA and Q-learning on the noisy Gridworld with
  $\varepsilon$-decay and compares the greedy policies against the exact
  $Q^*$ from value iteration — they should match on states that matter.

## Exercises

See [exercises/problems.md](../exercises/problems.md), problems 6–7.
