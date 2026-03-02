"""REINFORCE (vanilla policy gradient) with a batch baseline, in numpy.

Returns are normalized across a *batch* of episodes, not per episode -
per-episode normalization erases the "longer episodes are better" signal
because every episode ends up with mean-zero returns regardless of length.
"""
import numpy as np

from cartpole import CartPole


class Policy:
    """Two-layer softmax policy: 4 -> 32 -> 2."""

    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, 0.1, (4, 32))
        self.b1 = np.zeros(32)
        self.W2 = rng.normal(0, 0.1, (32, 2))
        self.b2 = np.zeros(2)

    def params(self):
        return [self.W1, self.b1, self.W2, self.b2]

    def forward(self, s):
        h = np.tanh(s @ self.W1 + self.b1)
        logits = h @ self.W2 + self.b2
        e = np.exp(logits - logits.max())
        return e / e.sum(), h

    def grads(self, s, h, probs, action):
        """d log pi(a|s) / d params."""
        dlogits = -probs
        dlogits[action] += 1.0
        dW2 = np.outer(h, dlogits)
        db2 = dlogits
        dh = self.W2 @ dlogits
        dpre = dh * (1 - h ** 2)
        dW1 = np.outer(s, dpre)
        db1 = dpre
        return dW1, db1, dW2, db2


def discounted_returns(rewards, gamma=0.99):
    G, out = 0.0, []
    for r in reversed(rewards):
        G = r + gamma * G
        out.append(G)
    return np.array(out[::-1])


def rollout(env, policy, rng, max_steps):
    s = env.reset()
    traj, rewards = [], []
    for _ in range(max_steps):
        probs, h = policy.forward(s)
        a = rng.choice(2, p=probs)
        traj.append((s, h, probs, a))
        s, r, done = env.step(a)
        rewards.append(r)
        if done:
            break
    return traj, rewards


def train(iterations=150, batch=10, lr=0.02, gamma=0.99, max_steps=500,
          seed=0, log_every=10):
    env = CartPole(seed)
    policy = Policy(seed)
    rng = np.random.default_rng(seed)
    history = []

    for it in range(iterations):
        episodes = [rollout(env, policy, rng, max_steps) for _ in range(batch)]
        all_returns = np.concatenate(
            [discounted_returns(r, gamma) for _, r in episodes])
        mean, std = all_returns.mean(), all_returns.std() + 1e-8

        acc = [np.zeros_like(p) for p in policy.params()]
        for traj, rewards in episodes:
            returns = (discounted_returns(rewards, gamma) - mean) / std
            for (s_t, h_t, probs_t, a_t), G in zip(traj, returns):
                for buf, g in zip(acc, policy.grads(s_t, h_t, probs_t, a_t)):
                    buf += G * g
        for p, g in zip(policy.params(), acc):
            p += lr * g / batch

        avg_len = np.mean([len(r) for _, r in episodes])
        history.append(avg_len)
        if (it + 1) % log_every == 0:
            print(f"iter {it + 1:3d}  avg episode length {avg_len:6.1f}")
        if avg_len >= 475:
            print(f"solved at iteration {it + 1} "
                  f"({(it + 1) * batch} episodes)")
            break
    return policy, history


if __name__ == "__main__":
    train()
