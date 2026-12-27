"""Cache fixed graph operators. The inputs to the first SAGE layer are constant."""
import argparse
import hashlib
from pathlib import Path
import torch
import train


class Propagate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, at, x):
        ctx.save_for_backward(at)
        return a @ x

    @staticmethod
    def backward(ctx, grad):
        (at,) = ctx.saved_tensors
        return None, None, at @ grad.contiguous()


def prepare_graph(group, name):
    x, sym, avg = train.graph(group, name)
    sage = torch.cat((x, avg @ x), dim=1)
    return x, sym, avg, sage, sym.t().to_sparse_csr(), avg.t().to_sparse_csr()


class CachedNet(train.Net):
    def forward(self, data):
        x, sym, avg, sage, sym_t, avg_t = data
        for i, (lin, bn) in enumerate(zip(self.linears, self.norms)):
            if self.sage:
                x = lin(sage if i == 0 else torch.cat((x, Propagate.apply(avg, avg_t, x)), dim=1))
            else:
                x = Propagate.apply(sym, sym_t, lin(x))
            x = train.F.dropout(train.F.relu(bn(x)), 0.4, training=self.training)
        return self.head(x), x


def test_gradients():
    torch.manual_seed(17)
    for n in (16, 91):
        x = torch.randn(n, 256)
        sym = torch.rand(n, n)
        sym = torch.where(sym > .8, sym, 0.).to_sparse_csr()
        avg = (sym.to_dense() * .5).to_sparse_csr()
        extra = (torch.cat([x, avg @ x], 1), sym.t().to_sparse_csr(), avg.t().to_sparse_csr())
        for sage in (False, True):
            base, fast = train.Net(sage, 5), CachedNet(sage, 5)
            fast.load_state_dict(base.state_dict())
            outputs = []
            for net, graph in ((base, (x, sym, avg)), (fast, (x, sym, avg, *extra))):
                torch.manual_seed(42)
                z = net(graph)[0]
                z.square().sum().backward()
                outputs.append(z)
            torch.testing.assert_close(*outputs, rtol=0., atol=0.)
            for left, right in zip(base.parameters(), fast.parameters()):
                torch.testing.assert_close(left.grad, right.grad, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("part", type=int)
    parser.add_argument("workers", type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    test_gradients()
    train.Net = CachedNet
    for group, names in train.GROUPS.items():
        graphs = {name: prepare_graph(group, name) for name in names}
        jobs = [(origin, model, seed) for origin in names for model in train.MODELS for seed in train.SEEDS]
        for job in jobs[args.part::args.workers]:
            train.fit(group, *job, graphs)
        del graphs
