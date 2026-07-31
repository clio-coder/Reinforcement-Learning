# 3. Model-Free Methods: Monte Carlo, TD, SARSA, Q-Learning

When the transition probabilities $P_{sa}$ and reward function are
**unknown** and we can only *interact* with the environment, we can either
estimate a model (end of note 02) or learn values directly from experience —
**model-free** reinforcement learning.

## Monte Carlo evaluation

To estimate $V^\pi(s)$: run many episodes under $\pi$, record the empirical
return following each visit to $s$, and average. Unbiased, but each estimate
uses a whole episode (high variance, no bootstrapping), and it only applies
to episodic tasks.

## Temporal-difference learning: TD(0)

After observing one transition $(s_t, r_t, s_{t+1})$, update

$$V(s_t) := V(s_t) + \alpha \left[ \underbrace{r_t + \gamma V(s_{t+1})}_{\text{TD target}} - V(s_t) \right]$$

The bracketed quantity is the **TD error** $\delta_t$: the difference
between the current estimate and a one-step bootstrapped estimate. TD
trades a little bias (it leans on its own estimate $V(s_{t+1})$) for much
lower variance and fully online updates.

## SARSA (on-policy control)

Learn $Q$ for the policy currently being followed. On each transition
$(s_t, a_t, r_t, s_{t+1}, a_{t+1})$ — the tuple that names the algorithm —

$$Q(s_t, a_t) := Q(s_t, a_t) + \alpha \left[ r_t + \gamma\, Q(s_{t+1}, a_{t+1}) - Q(s_t, a_t) \right]$$

where $a_{t+1}$ is the action the (ε-greedy) policy actually takes next.
SARSA evaluates the exploring policy itself, so it learns "safe" behavior
that accounts for its own exploration mistakes.

## Q-learning (off-policy control)

Bootstrap with the *best* next action rather than the one actually taken:

$$Q(s_t, a_t) := Q(s_t, a_t) + \alpha \left[ r_t + \gamma \max_{a'} Q(s_{t+1}, a') - Q(s_t, a_t) \right]$$

This is a stochastic approximation to the Bellman optimality equation for
$Q^*$ (note 01). Because the target ignores the behavior policy's next
action, Q-learning learns $Q^*$ **while following any sufficiently
exploratory policy** — it is *off-policy*.

**Convergence** (tabular case): $Q \to Q^*$ with probability 1 provided
every state–action pair is visited infinitely often and the step sizes
satisfy the Robbins–Monro conditions $\sum_t \alpha_t = \infty$,
$\sum_t \alpha_t^2 < \infty$.

## Exploration vs. exploitation

Acting greedily with respect to a half-learned $Q$ can lock in bad
estimates: pairs never visited never get corrected. The standard fix is the
**ε-greedy** policy:

$$a = \begin{cases} \text{random action} & \text{with probability } \varepsilon \\ \arg\max_a Q(s,a) & \text{with probability } 1 - \varepsilon \end{cases}$$

usually with $\varepsilon$ decayed over training (explore early, exploit
late). Alternatives: optimistic initialization of $Q$, softmax/Boltzmann
action selection.

## Summary table

| Algorithm | Learns | Bootstraps? | On/off-policy | Needs model? |
|---|---|---|---|---|
| Monte Carlo | $V^\pi$ or $Q^\pi$ | no | on | no |
| TD(0) | $V^\pi$ | yes | on | no |
| SARSA | $Q^\pi$ (ε-greedy $\pi$) | yes | on | no |
| Q-learning | $Q^*$ | yes | off | no |
| Value iteration (note 02) | $V^*$ | yes | — | **yes** |

## Code

[`code/q_learning.py`](../code/q_learning.py) runs tabular Q-learning on the
gridworld and reports the max-norm gap between the learned greedy values and
the exact $V^*$ from value iteration.

## Checklist

- [ ] I can write the TD(0), SARSA, and Q-learning updates from memory.
- [ ] I can explain the single symbol that makes Q-learning off-policy.
- [ ] I can explain the bias/variance trade between MC and TD targets.
- [ ] I know the conditions for tabular Q-learning to converge.
