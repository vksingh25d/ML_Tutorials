import numpy as np
import tensorflow as tf
import keras

keras.utils.set_random_seed(42)


def log_prob(a, logits):
    return -tf.nn.sparse_softmax_cross_entropy_with_logits(a, logits)


def mlp(out):
    return keras.Sequential([keras.Input((7,)),
                             keras.layers.Dense(64, activation="tanh"),
                             keras.layers.Dense(64, activation="tanh"),
                             keras.layers.Dense(out)])


class PolicyKeras:
    def __init__(self):
        self.actor, self.critic = mlp(5), mlp(1)

    def logits(self, obs, mask):
        return tf.where(mask, self.actor(obs), -1e9)

    def act(self, obs, mask, greedy=False):
        lg = self.logits(obs, mask)
        if greedy:
            a = tf.argmax(lg, -1)
        else:
            a = tf.random.categorical(lg, 1)[:, 0]
        v = self.critic(obs)[:, 0]
        return a.numpy(), log_prob(a, lg).numpy(), v.numpy()


def make_update(net, opt, clip=0.2, epochs=4, mb=512):
    w = net.actor.trainable_variables + net.critic.trainable_variables

    @tf.function
    def step(o, m, a, old, adv, ret):
        with tf.GradientTape() as tape:
            lg = net.logits(o, m)
            ratio = tf.exp(log_prob(a, lg) - old)
            clipped = tf.clip_by_value(ratio, 1 - clip, 1 + clip)
            surr = tf.minimum(ratio * adv, clipped * adv)
            pi_loss = -tf.reduce_mean(surr)
            v_loss = tf.reduce_mean((net.critic(o)[:, 0] - ret) ** 2)
            p = tf.nn.softmax(lg)
            ent = -tf.reduce_sum(p * tf.math.log(p + 1e-9), -1)
            loss = pi_loss + 0.5 * v_loss - 0.01 * tf.reduce_mean(ent)
        opt.apply_gradients(zip(tape.gradient(loss, w), w))

    def ppo_update(b):
        for _ in range(epochs):
            idx = np.random.permutation(len(b["obs"]))
            for s in range(0, len(idx), mb):
                i = idx[s:s + mb]
                step(*(b[k][i] for k in
                       ("obs", "mask", "a", "logp", "adv", "ret")))
    return ppo_update
