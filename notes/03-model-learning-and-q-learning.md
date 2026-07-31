# 3. Learning a Model from Data, and Q-Learning

Value and policy iteration assume the transition probabilities $\{P_{sa}\}$
(and sometimes $R$) are known. In most real problems they are not — the agent
only gets to *interact* with the environment. There are two broad responses.

## 3.1 Model-based RL: estimate the MDP, then plan

Execute some policy (or explore randomly) to collect trajectories

$$
s_0^{(i)} \xrightarrow{a_0^{(i)}} s_1^{(i)} \xrightarrow{a_1^{(i)}} s_2^{(i)} \cdots
$$

and estimate the transition model by **maximum likelihood** — empirical
counts:

$$
\hat{P}_{sa}(s') =
\frac{\#\{\text{times } (s, a) \text{ led to } s'\}}
     {\#\{\text{times } (s, a) \text{ was taken}\}}.
$$

(If $(s,a)$ was never visited, fall back to uniform $1/|S|$.) $R$ is estimated
the same way if unknown: the average observed reward at each state. Then run
value iteration on $(\hat P, \hat R)$ as if the estimates were the truth.

A practical loop alternates the two:

1. Act in the environment using the current policy $\pi$ (with some
   exploration), collecting new transitions.
2. Re-fit $\hat P$, $\hat R$ from **all** data so far.
3. Re-solve for $\pi$ with value iteration.

A useful trick from lecture: initialize each value-iteration solve from the
previous solution rather than from zero — warm-starting makes the inner solves
cheap after the first.

## 3.2 Model-free RL: Q-learning

Alternatively, skip the model entirely and learn $Q^*$ directly. Recall
(note 1, §1.4) that

$$
Q^{*}(s,a) = R(s) + \gamma \sum_{s'} P_{sa}(s') \max_{a'} Q^{*}(s', a'),
$$

and that the optimal policy is $\pi^*(s) = \arg\max_a Q^*(s,a)$ — no model
needed *if we have $Q^*$*.

The expectation over $s'$ is the obstacle: we cannot compute it without
$P_{sa}$. But we can **sample** it. After observing a single transition
$(s, a, r, s')$, form the *TD target* $r + \gamma \max_{a'} Q(s', a')$ — an
unbiased sample of the right-hand side — and move the current estimate a small
step toward it:

$$
Q(s,a) := Q(s,a) + \alpha \left[ \underbrace{r + \gamma \max_{a'} Q(s',a')}_{\text{target}} - Q(s,a) \right].
$$

Here $\alpha$ is a learning rate. The bracketed quantity is the **temporal
difference error**. If $s'$ is terminal, the target is just $r$.

### Exploration: ε-greedy

Q-learning learns about the pairs it visits, so the behavior policy must keep
visiting everything. The standard fix is **ε-greedy**: with probability
$\epsilon$ act uniformly at random, otherwise act greedily w.r.t. the current
$Q$. Decaying $\epsilon$ over time moves smoothly from exploration to
exploitation.

### Off-policy convergence

Q-learning is **off-policy**: the update's $\max_{a'}$ evaluates the *greedy*
policy regardless of the (exploratory) action actually taken next. Under
standard conditions — every $(s,a)$ visited infinitely often, learning rates
satisfying $\sum \alpha_t = \infty$, $\sum \alpha_t^2 < \infty$ — tabular
Q-learning converges to $Q^*$ with probability 1. The intuition mirrors value
iteration: each update is a noisy, single-state application of the Bellman
optimality backup, and the contraction property still pulls the estimates
toward the fixed point despite the noise.

## 3.3 Model-based vs. model-free

| | Model-based | Model-free (Q-learning) |
|---|---|---|
| What is learned | $\hat P, \hat R$, then plan | $Q^*$ directly |
| Sample efficiency | High — every transition improves the global model | Lower — each transition updates one $(s,a)$ entry |
| Compute | Repeated planning solves | One cheap update per step |
| When the model class is wrong | Suffers bias | Unaffected |

[`q_learning.py`](../src/q_learning.py) runs tabular Q-learning on the
gridworld with ε-greedy exploration and decaying rates, then compares the
learned greedy policy against the exact optimal policy from value iteration —
on the non-terminal states they should agree (values match to within
stochastic-approximation error).
