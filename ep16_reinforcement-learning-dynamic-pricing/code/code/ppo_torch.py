import torch
import torch.nn as nn

torch.manual_seed(42)


def mlp(out):
    return nn.Sequential(nn.Linear(7, 64), nn.Tanh(),
                         nn.Linear(64, 64), nn.Tanh(),
                         nn.Linear(64, out))


class PolicyTorch(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor, self.critic = mlp(5), mlp(1)

    def dist(self, obs, mask):
        logits = self.actor(obs).masked_fill(~mask, -1e9)
        return torch.distributions.Categorical(logits=logits)

    @torch.no_grad()
    def act(self, obs, mask, greedy=False):
        o, m = torch.as_tensor(obs), torch.as_tensor(mask)
        d = self.dist(o, m)
        a = d.probs.argmax(-1) if greedy else d.sample()
        v = self.critic(o)[:, 0]
        return a.numpy(), d.log_prob(a).numpy(), v.numpy()


def ppo_update(net, opt, b, clip=0.2, epochs=4, mb=512):
    o, m, a, old, adv, ret = (torch.as_tensor(b[k]) for k in
                              ("obs", "mask", "a", "logp", "adv", "ret"))
    for _ in range(epochs):
        for i in torch.randperm(len(o)).split(mb):
            d = net.dist(o[i], m[i])
            ratio = torch.exp(d.log_prob(a[i]) - old[i])
            clipped = ratio.clamp(1 - clip, 1 + clip)
            surr = torch.min(ratio * adv[i], clipped * adv[i])
            pi_loss = -surr.mean()
            v_loss = (net.critic(o[i])[:, 0] - ret[i]).pow(2).mean()
            loss = pi_loss + 0.5 * v_loss - 0.01 * d.entropy().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
