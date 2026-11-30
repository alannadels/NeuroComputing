"""Telemetry measures our update against the true gradient correctly."""
import json

import torch
from torch import nn

from neuron_games.cnn.local_rule import LocalRule
from neuron_games.cnn.telemetry import Telemetry
from neuron_games.guard import forbid_autograd


def _net():
    torch.manual_seed(0)
    return nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(8, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(8 * 4 * 4, 10)).double()


def _one_step(tmp_path, feedback, keep):
    net = _net()
    rule = LocalRule(net, feedback=feedback)
    tel = Telemetry(tmp_path, net, torch.device("cpu"), layer_every=1, grad_every=1)
    rule.mark = tel.mark
    x = torch.randn(16, 3, 16, 16, dtype=torch.double)
    y = torch.randint(0, 10, (16,))
    tel.begin(0)
    with forbid_autograd():
        logits, saved, act = rule.forward(x)
        tel.relu_stats([saved[i] for i in rule.relus])
        out = rule.compute_grads(logits, saved, y, act, keep=keep)
        tel.grad_stats(out["loss"], out["kept"])
    tel.reference(x, y, out["sel"])
    tel.alignment(rule)
    tel.end()
    tel.close()
    return json.loads((tmp_path / "telemetry.jsonl").read_text().splitlines()[0]), tel


def test_symmetric_feedback_matches_true_gradient(tmp_path):
    row, tel = _one_step(tmp_path, "symmetric", 1.0)
    for name, v in row["grad_vs_true"]["masked"].items():
        assert v["cos"] > 0.9999 and abs(v["size"] - 1) < 1e-4, (name, v)
    assert tel.reference_autograd_calls == 1
    assert all(abs(c - 1) < 1e-9 for c in row["b_vs_w"].values())


def test_gated_rows_reported(tmp_path):
    row, _ = _one_step(tmp_path, "kolen_pollack", 0.5)
    assert row["kept"] == 8
    assert set(row["grad_vs_true"]) == {"masked", "subset"}
    assert len(row["relu_on"]) == 2 and "update_ratio" in row


def test_gate_norm_full_scales_update_by_kept_fraction():
    """Averaging over the full batch = the kept-average update times k / n, in every layer."""
    grads = {}
    for norm in ("kept", "full"):
        net = _net()
        rule = LocalRule(net, feedback="kolen_pollack", seed=3)
        torch.manual_seed(1)
        x = torch.randn(16, 3, 16, 16, dtype=torch.double)
        y = torch.randint(0, 10, (16,))
        with forbid_autograd():
            logits, saved, act = rule.forward(x)
            rule.compute_grads(logits, saved, y, act, keep=0.25, gate_norm=norm)
        grads[norm] = [p.grad.clone() for p in net.parameters()]
    for a, b in zip(grads["kept"], grads["full"]):
        assert torch.allclose(b, a * 4 / 16, atol=1e-12)


def test_bn_backward_for_kept_rows_matches_autograd():
    """gate_bn="full": for the kept rows, dx / dgamma / dbeta equal autograd's for the
    loss of the kept rows through a full-batch BatchNorm (1d and 2d)."""
    from neuron_games.cnn.local_rule import bn_backward_rows
    torch.manual_seed(0)
    for shape in ((32, 6), (32, 6, 5, 5)):
        bn = (nn.BatchNorm1d(6) if len(shape) == 2 else nn.BatchNorm2d(6)).double()
        with torch.no_grad():
            bn.weight.uniform_(0.5, 1.5)
        x = torch.randn(*shape, dtype=torch.double, requires_grad=True)
        sel = torch.tensor([1, 4, 5, 9, 20, 31])
        dy = torch.randn(len(sel), *shape[1:], dtype=torch.double)
        out = bn(x)
        (out[sel] * dy).sum().backward()
        dims = (0,) if len(shape) == 2 else (0, 2, 3)
        var, mean = torch.var_mean(x.detach(), dims, correction=0)
        dx, dg, db = bn_backward_rows(dy, x.detach()[sel], mean, (var + bn.eps).rsqrt(),
                                      bn.weight.detach(), shape[0])
        assert torch.allclose(dx, x.grad[sel], atol=1e-10)
        assert torch.allclose(dg, bn.weight.grad, atol=1e-10)
        assert torch.allclose(db, bn.bias.grad, atol=1e-10)


def test_b_init_sign_matches_w_signs_and_random_sizes():
    import torch
    from torch import nn
    from neuron_games.cnn.local_rule import LocalRule
    torch.manual_seed(0)
    net = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.ReLU(), nn.Conv2d(4, 5, 3, padding=1),
                        nn.ReLU(), nn.Flatten(), nn.Linear(5 * 4 * 4, 3))
    r = LocalRule(net, seed=3)
    s = LocalRule(net, seed=3, b_init="sign")
    for i in r.B:
        w = net[i].weight
        assert torch.equal(s.B[i].abs(), r.B[i].abs())
        assert torch.equal(torch.sign(s.B[i]), torch.sign(w))
