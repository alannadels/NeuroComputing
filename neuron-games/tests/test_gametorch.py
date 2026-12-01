"""gametorch: the model's own forward + our .backward() equals the LocalRule path,
and equals autograd when the feedback weights equal the forward weights."""
import torch
import torch.nn.functional as F

from neuron_games import gametorch
from neuron_games.cnn import LocalRule, build_vgg8b
from neuron_games.guard import count_autograd_calls, forbid_autograd


def _net(seed=0):
    torch.manual_seed(seed)
    return build_vgg8b(3, 32, 10, width=1 / 16).double()


def _batch(n=8, seed=1):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(n, 3, 32, 32, generator=g, dtype=torch.float64),
            torch.randint(0, 10, (n,), generator=g))


def _grads(net):
    return {n: p.grad.clone() for n, p in net.named_parameters()}


def test_own_forward_matches_local_rule_path():
    x, y = _batch()
    a = _net()
    ra = LocalRule(a, seed=5)
    with forbid_autograd():
        la, sa, aa = ra.forward(x)
        ra.compute_grads(la, sa, y, aa)
    b = _net()
    gt = gametorch.attach(b, seed=5)
    with forbid_autograd(), count_autograd_calls() as calls:
        logits = b(x)                                     # the model's own forward
        gt.cross_entropy(logits, y).backward()
    assert calls.calls == 0
    torch.testing.assert_close(logits, la)
    ga, gb = _grads(a), _grads(b)
    for k in ga:
        torch.testing.assert_close(gb[k], ga[k], rtol=1e-10, atol=1e-12, msg=k)


def test_symmetric_feedback_equals_autograd():
    x, y = _batch()
    ref = _net()
    F.cross_entropy(ref(x), y).backward()
    net = _net()
    gt = gametorch.attach(net)
    for i in gt.rule.B:
        gt.rule.B[i] = gt.rule.mods[i].weight.detach().clone()
    with forbid_autograd():
        gt.cross_entropy(net(x), y).backward()
    for n, p in ref.named_parameters():
        torch.testing.assert_close(dict(net.named_parameters())[n].grad, p.grad,
                                   rtol=1e-8, atol=1e-10, msg=n)


def test_optimizer_hooks_apply_kolen_pollack():
    x, y = _batch()
    net = _net()
    opt = torch.optim.SGD(net.parameters(), lr=0.05)
    gt = gametorch.attach(net, opt, decay=0.1)
    i = gt.rule.weighted[-1]
    gap0 = (gt.rule.B[i] - net[i].weight).norm()
    with forbid_autograd():
        loss = gt.cross_entropy(net(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    gap1 = (gt.rule.B[i] - net[i].weight).norm()
    torch.testing.assert_close(gap1, 0.9 * gap0, rtol=1e-6, atol=1e-9)


def test_eval_mode_and_detach_leave_model_usable():
    x, _ = _batch()
    net = _net()
    gt = gametorch.attach(net)
    net.eval()
    with torch.no_grad():
        out = net(x)
    assert out.shape == (8, 10)
    gt.detach()
    with torch.no_grad():
        assert net(x).shape == (8, 10)


def test_bn_stats_from_running_update_and_inplace_guard():
    """gametorch reads BatchNorm's batch statistics back from its running-stat update;
    they must equal a direct pass (float32, on GPU if available). A ReLU output changed
    in place after the forward must be refused."""
    from torch import nn
    from neuron_games.gametorch import attach
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    net = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
                        nn.Flatten(), nn.Linear(16 * 8 * 8, 10)).to(dev)
    gt = attach(net)
    for _ in range(3):                                  # running stats away from their init
        x = torch.randn(64, 3, 8, 8, device=dev) * 3 + 1
        net(x)
        gt._saved = [None] * len(gt.mods)
    conv_out = net[0](x)
    var, mean = torch.var_mean(conv_out, (0, 2, 3), correction=0)
    y0 = torch.zeros(64, dtype=torch.long, device=dev)
    _, m_rec, istd_rec = gt.cross_entropy(net(x), y0)._saved[1]
    assert torch.allclose(m_rec, mean, rtol=1e-4, atol=1e-5)
    assert torch.allclose(istd_rec, (var + net[1].eps).rsqrt(), rtol=1e-4)
    y = torch.randint(0, 10, (64,), device=dev)
    logits = net(x)
    loss = gt.cross_entropy(logits, y)
    loss._saved[2].mul_(2.0)                            # in-place change of the ReLU output
    try:
        loss.backward()
        raise AssertionError("in-place change was not detected")
    except RuntimeError as e:
        assert "in place" in str(e)


def test_grouped_feedback_matches_masked_dense_and_preserves_kp_updates():
    x, y = _batch()
    dense, grouped = _net(), _net()
    dense_opt = torch.optim.SGD(dense.parameters(), lr=0.01)
    grouped_opt = torch.optim.SGD(grouped.parameters(), lr=0.01)
    dense_gt = gametorch.attach(dense, dense_opt, seed=5)
    grouped_gt = gametorch.attach(grouped, grouped_opt, seed=5)
    i = 3  # Conv2
    inputs = torch.tensor([4, 0, 6, 2, 1, 5, 3, 7])
    outputs = torch.arange(16).roll(3)
    grouped_gt.rule.group_feedback(i, inputs, outputs)
    mask = torch.zeros_like(dense_gt.rule.B[i], dtype=torch.bool)
    for in_group, out_group in zip(inputs.chunk(2), outputs.chunk(2)):
        mask[out_group[:, None], in_group] = True
    for _ in range(2):
        dense_gt.rule.B[i].masked_fill_(~mask, 0)
        with forbid_autograd():
            dense_logits, grouped_logits = dense(x), grouped(x)
            dense_gt.cross_entropy(dense_logits, y).backward()
            grouped_gt.cross_entropy(grouped_logits, y).backward()
        torch.testing.assert_close(grouped_logits, dense_logits)
        for actual, expected in zip(grouped.parameters(), dense.parameters()):
            torch.testing.assert_close(actual.grad, expected.grad)
        dense_opt.step()
        grouped_opt.step()
        expected = grouped_gt.rule._feedback_blocks(dense_gt.rule.B[i])
        torch.testing.assert_close(grouped_gt.rule.B[i], expected)


def test_skipped_convolution_still_sends_credit_and_holds_its_weights():
    x, y = _batch()
    dense, gated = _net(), _net()
    opt_dense = torch.optim.SGD(dense.parameters(), lr=0.01, momentum=0.9)
    opt_gated = torch.optim.SGD(gated.parameters(), lr=0.01, momentum=0.9)
    gt_dense = gametorch.attach(dense, opt_dense, seed=5)
    gt_gated = gametorch.attach(gated, opt_gated, seed=5)
    for net, gt, opt in ((dense, gt_dense, opt_dense), (gated, gt_gated, opt_gated)):
        with forbid_autograd():
            gt.cross_entropy(net(x), y).backward()
        opt.step()

    i = 10  # Conv4
    gt_gated.rule.plasticity_gate = lambda index, activations, error: index != i
    weight = gated[i].weight
    w_before = weight.detach().clone()
    b_before = gt_gated.rule.B[i].clone()
    momentum = opt_gated.state[weight]["momentum_buffer"].clone()
    with forbid_autograd():
        gt_dense.cross_entropy(dense(x), y).backward()
        gt_gated.cross_entropy(gated(x), y).backward()
    assert weight.grad is None
    torch.testing.assert_close(gated[7].weight.grad, dense[7].weight.grad)
    opt_gated.step()
    torch.testing.assert_close(weight, w_before)
    torch.testing.assert_close(gt_gated.rule.B[i], b_before)
    torch.testing.assert_close(opt_gated.state[weight]["momentum_buffer"], momentum)


def test_feedback_send_gate_stops_only_upstream_credit_and_forces_refresh():
    from neuron_games.cnn.train import FeedbackSendGate

    gate = FeedbackSendGate(7, "adaptive")
    assert gate(torch.ones(2))
    assert not gate(torch.full((2,), 0.5))
    assert gate(torch.full((2,), 0.25))
    assert gate.last_decision["reason"] == "refresh"

    net = _net()
    opt = torch.optim.SGD(net.parameters(), lr=0.01, momentum=0.9)
    gt = gametorch.attach(net, opt, seed=5)
    gt.rule.feedback_send_gates = {7: FeedbackSendGate(7, "matched", [1])}
    x, y = _batch()
    with forbid_autograd():
        gt.cross_entropy(net(x), y).backward()
    opt.step()
    w = net[3].weight.detach().clone()
    b = gt.rule.B[3].clone()
    with forbid_autograd():
        loss = gt.cross_entropy(net(x), y)
        prior_grad = net[3].weight.grad
        probe = gt.probe_ungated_feedback(loss)
        assert net[3].weight.grad is prior_grad
        assert gt.rule.feedback_send_gates[7].step == 1
        assert probe[3].norm() > 0
        loss.backward()
    assert net[7].weight.grad is not None
    assert net[3].weight.grad is None
    assert net[0].weight.grad is None
    assert gt.rule.feedback_send_gates[7].last_decision["sent"] is False
    opt.step()
    torch.testing.assert_close(net[3].weight, w)
    torch.testing.assert_close(gt.rule.B[3], b)


def test_coarse_feedback_remaps_to_input_shape_and_keeps_credit_across_layers():
    from neuron_games.cnn.local_rule import coarse_conv_feedback, conv_feedback
    from neuron_games.cnn.train import FeedbackSendGate

    mono = torch.nn.Conv2d(2, 3, 1, bias=False).double()
    coarse = torch.randn(2, 3, 3, 4, dtype=torch.double)
    sig = F.interpolate(coarse, scale_factor=2, mode="nearest")[..., :5, :7]
    expected = conv_feedback(sig, mono.weight, mono, (2, 2, 5, 7))
    torch.testing.assert_close(coarse_conv_feedback(sig, mono.weight, mono, expected.shape), expected)

    net = _net()
    gt = gametorch.attach(net)
    gt.rule.feedback_send_gates = {i: FeedbackSendGate(i, "matched", [0], coarse=True) for i in (3, 7, 10)}
    x, y = _batch()
    with forbid_autograd():
        gt.cross_entropy(net(x), y).backward()
    assert all(net[i].weight.grad.norm() > 0 for i in (0, 3, 7, 10))
    assert all(gate.last_decision["route"] == "coarse" for gate in gt.rule.feedback_send_gates.values())


def test_spatial_weight_update_is_unbiased_over_four_phases():
    from neuron_games.cnn.credit_budget import sampled_weight_update
    from neuron_games.cnn.local_rule import conv_weight_update

    for conv in (torch.nn.Conv2d(4, 6, 3, padding=1),
                 torch.nn.Conv2d(4, 6, (3, 2), stride=(2, 1), padding=(2, 0), dilation=(2, 1), groups=2)):
        conv = conv.double()
        x = torch.randn(2, 4, 13, 11, dtype=torch.double)
        sig = torch.randn_like(conv(x))
        partials = [sampled_weight_update(x, sig, conv, phase) for phase in range(4)]
        expected = conv_weight_update(x, sig, conv)
        torch.testing.assert_close(torch.stack(partials).mean(0), expected)
        for grid in ((2, 1), (1, 2)):
            halves = [sampled_weight_update(x, sig, conv, phase, grid=grid) for phase in range(2)]
            torch.testing.assert_close(torch.stack(halves).mean(0), expected)


def test_credit_and_fixed_schedules_spend_equal_update_budgets():
    from neuron_games.cnn.credit_budget import CreditUpdateBudget

    conv = torch.nn.Conv2d(2, 2, 3, padding=1).double()
    x = torch.randn(2, 2, 5, 5, dtype=torch.double)
    sig = torch.randn_like(x)
    arms = [CreditUpdateBudget([0], a, seed=1) for a in ("fixed", "credit")]
    arms[1].history[0].extend([0.5, 0.6, 0.7, 0.8])
    decisions = [[], []]
    for b in range(19):
        for arm, record in zip(arms, decisions):
            if b == 2 and arm.mode == "credit":
                arm.pending_credit[0] = torch.tensor(-0.5)
            arm.begin_step(b, 19)
            arm.weight_update(0, x, sig, conv)
            record.append(b if arm.last_decisions[0]["full"] else None)
    assert decisions[0] != decisions[1]
    assert arms[0].full_counts == arms[1].full_counts == {0: 5}
    assert arms[0].sampled_counts == arms[1].sampled_counts == {0: 14}



def test_faithful_budget_requires_both_update_and_credit_alignment():
    from neuron_games.cnn.credit_budget import FaithfulCreditBudget

    conv = torch.nn.Conv2d(2, 2, 3, padding=1).double()
    x = torch.randn(2, 2, 5, 5, dtype=torch.double)
    sig = torch.randn_like(x)
    budget = FaithfulCreditBudget([0], seed=1)
    budget.begin_step(0, 4)
    budget.weight_update(0, x, sig, conv)
    assert budget.last_decisions[0]["audit"] and budget.last_decisions[0]["full"]
    budget.pending_quality[0] = torch.tensor([0.9, 0.4])
    budget.begin_step(1, 4)
    budget.weight_update(0, x, sig, conv)
    assert budget.last_decisions[0]["full"]
    budget.pending_quality[0] = torch.tensor([0.9, 0.8])
    budget.begin_step(2, 4)
    budget.weight_update(0, x, sig, conv)
    assert not budget.last_decisions[0]["full"]
