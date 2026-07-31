# 3. Model-Free Methods

Model-based RL (note 1) estimates $P_{sa}$ and then plans. **Model-free**
methods skip the model and learn value functions directly from sampled
transitions $(s, a, r, s')$.

## Monte Carlo evaluation

To estimate $V^\pi(s)$: run episodes under $\pi$, record the discounted
return $G_t = r_t + \gamma r_{t+1} + \gamma^2 r_{t+2} + \cdots$ following
each visit to $s$, and average. Unbiased, but high variance and only updates
at episode end.

## Temporal-difference (TD) learning

Update $V$ from a single transition using the Bellman equation as a target:

$$V(s_t) := V(s_t) + \alpha \big[\underbrace{r_t + \gamma V(s_{t+1})}_{\text{TD target}} - V(s_t)\big]$$

The bracketed quantity is the **TD error**. TD bootstraps (uses its own
estimate $V(s_{t+1})$ in the target), trading a little bias for much lower
variance than Monte Carlo, and it learns online, one step at a time.

## Q-functions

To act without a model we need values over **state–action pairs**:

$$Q^\pi(s, a) = \mathbb{E}\big[ r_0 + \gamma r_1 + \cdots \mid s_0 = s,\, a_0 = a,\, \text{then } \pi \big]$$

Greedy action selection $\arg\max_a Q(s, a)$ needs no transition
probabilities — this is what makes model-free control possible. The optimal
$Q^*$ satisfies

$$Q^*(s, a) = \mathbb{E}_{s' \sim P_{sa}}\big[ R(s) + \gamma \max_{a'} Q^*(s', a') \big].$$

## SARSA (on-policy TD control)

Update toward the value of the action **actually taken next**:

$$Q(s, a) := Q(s, a) + \alpha \big[ r + \gamma Q(s', a') - Q(s, a) \big]$$

where $a'$ is sampled from the current (e.g. $\epsilon$-greedy) policy.
SARSA evaluates the policy it is following, exploration included.

## Q-learning (off-policy TD control)

Update toward the **greedy** value regardless of the action taken next:

$$Q(s, a) := Q(s, a) + \alpha \big[ r + \gamma \max_{a'} Q(s', a') - Q(s, a) \big]$$

Q-learning learns $Q^*$ directly while behaving with any sufficiently
exploratory policy. Convergence to $Q^*$ holds (tabular case) if every
state–action pair is visited infinitely often and the step sizes satisfy
$\sum \alpha = \infty$, $\sum \alpha^2 < \infty$.

## Exploration vs. exploitation

Acting greedily on current estimates can lock in early mistakes. The
standard fix is **$\epsilon$-greedy**: with probability $\epsilon$ take a
random action, else the greedy one, typically annealing $\epsilon$ over
time. More refined schemes (optimistic initialization, UCB-style bonuses)
trade off faster.

## Function approximation

For large or continuous state spaces, replace the table with a
parameterized $Q_\theta(s, a)$ and do gradient steps on the squared TD
error — with a neural network this is DQN. The combination of function
approximation + bootstrapping + off-policy learning (the "deadly triad")
can diverge; targets networks and replay buffers are the standard
stabilizers.

See [code/q_learning.py](../code/q_learning.py): tabular Q-learning on the
gridworld recovers the same policy that value iteration computes with the
full model.
