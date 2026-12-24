import pytest
import torch

from config import Config
from model import DQN, NoisyLinear, encode_boards_gpu_log2


def test_cpu_matmul_equals_the_convolutions():
    torch.manual_seed(0)
    net = DQN(Config())
    x = encode_boards_gpu_log2(torch.randint(0, 16, (64, 4, 4)))
    by_conv = net.conv(x)
    by_matmul = net._conv_as_matmul(x)
    assert torch.allclose(by_conv, by_matmul, atol=1e-5)

    weights = list(net.conv.parameters())
    direction = torch.randn_like(by_conv)
    for a, b in zip(torch.autograd.grad((by_conv * direction).sum(), weights),
                    torch.autograd.grad((by_matmul * direction).sum(), weights)):
        assert torch.allclose(a, b, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")
def test_cpu_and_gpu_networks_agree():
    torch.manual_seed(0)
    net = DQN(Config()).eval()
    x = encode_boards_gpu_log2(torch.randint(0, 16, (64, 4, 4)))
    with torch.no_grad():
        on_cpu = net(x)
        on_gpu = net.to("mps")(x.to("mps")).cpu()
    assert torch.allclose(on_cpu, on_gpu, atol=1e-5)


def test_noise_is_factorized_fresh_and_off_in_eval():
    torch.manual_seed(0)
    layer = NoisyLinear(2000, 1000)
    first = layer.weight_epsilon.clone()
    layer.reset_noise()
    assert not torch.equal(first, layer.weight_epsilon)
    eps_in = layer.weight_epsilon[0] / layer.bias_epsilon[0]
    assert torch.allclose(layer.weight_epsilon, layer.bias_epsilon.outer(eps_in), atol=1e-4)
    # f(x) = sgn(x)·√|x| of a standard normal: mean 0, second moment E|x| = √(2/π)
    assert abs(eps_in.mean()) < 0.1 and abs((eps_in ** 2).mean() - 0.798) < 0.06

    x = torch.randn(3, 2000)
    layer.eval()
    assert torch.equal(layer(x), torch.nn.functional.linear(x, layer.weight_mu, layer.bias_mu))
