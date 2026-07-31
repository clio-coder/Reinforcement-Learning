# Exercises

Attempt these before reading [solutions.md](solutions.md). Problems marked
💻 involve modifying the code in `src/`.

## Chapter 1 — MDPs

**1.** Consider an MDP where every reward is shifted by a constant:
$R'(s) = R(s) + c$. Show that $V'^{\pi}(s) = V^{\pi}(s) + \frac{c}{1-\gamma}$
for every policy $\pi$, and conclude that the optimal *policy* is unchanged.
Why did we still bother with a negative living reward in Gridworld?

**2.** Show that for rewards bounded by $|R(s)| \le R_{\max}$, every value
function satisfies $|V^\pi(s)| \le \frac{R_{\max}}{1-\gamma}$.

**3.** 💻 In `gridworld.py`, set `living_reward=-2.0` (moving is very
painful) and rerun `dynamic_programming.py`. Explain the new policy near
the $-1$ terminal. Then try `living_reward=+0.1`. What does the agent do,
and why does the discount factor prevent the value from diverging?

## Chapter 2 — Dynamic programming

**4.** Prove that the Bellman optimality backup $B$ is a $\gamma$-contraction
in the max norm: $\|BV_1 - BV_2\|_\infty \le \gamma \|V_1 - V_2\|_\infty$.
(Hint: $|\max_a f(a) - \max_a g(a)| \le \max_a |f(a) - g(a)|$.)

**5.** 💻 Value iteration took ~41 sweeps on Gridworld with $\gamma = 0.99$
and tolerance $10^{-10}$... but wait, the contraction bound
$\gamma^k \|V_0 - V^*\|_\infty$ with $\gamma = 0.99$ predicts *thousands* of
sweeps to reach $10^{-10}$. Rerun with `gamma=0.5` and `gamma=0.999` and
tabulate the sweep counts. Why does Gridworld converge so much faster than
the worst-case bound? (Hint: think about what happens once the greedy policy
stops changing, and how far any state is from a terminal.)

## Chapter 3 — Model-free learning

**6.** Q-learning's update uses $\max_{a'} Q(s', a')$; SARSA's uses
$Q(s', a')$ for the actually-taken $a'$. Suppose training uses a *purely
greedy* behavior policy ($\varepsilon = 0$) throughout. (a) Do the two
updates still differ? (b) Why is this a bad idea regardless?

**7.** 💻 Make the Gridworld more dangerous: widen it and put a row of $-1$
pits along the bottom (or simply raise `slip_prob` to 0.2 and lower
`living_reward` to $-0.1$). Train SARSA and Q-learning with a *fixed*
$\varepsilon = 0.3$ (no decay) and compare the greedy policies near the
pits. Which algorithm hugs the danger, which detours, and why?

## Chapter 4 — Function approximation

**8.** In fitted value iteration, suppose the model is deterministic and
the features are one-hot indicators of a fine discretization (one feature
per cell). Show that the regression step recovers exact tabular value
iteration on the discretized MDP. What does this say about fitted VI's
relationship to discretization?

## Chapter 5 — Policy gradient

**9.** Prove the baseline doesn't bias the gradient: for any $b(s)$,
$\mathbb{E}_{a \sim \pi_\theta(\cdot \mid s)}\left[ b(s)\, \nabla_\theta \log \pi_\theta(a \mid s) \right] = 0.$

**10.** 💻 The tabular softmax policy can represent the optimal
deterministic policy only in the limit $\|\theta\| \to \infty$, so REINFORCE's
average return in `reinforce.py` plateaus slightly *below* the optimum.
Verify this claim: after training, print
$\max_a \pi_\theta(a \mid s)$ for each state. Which states remain least
deterministic, and how does that relate to the near-tie Q-values you can
compute with `q_from_v`?
