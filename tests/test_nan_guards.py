"""fp16 overflow guards and NaN protection in training (CPU, tiny tensors)."""
import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

from ledgar_ft.train.adapter import FP16_LIMIT, add_fp16_guards, nonfinite_params  # noqa: E402
from ledgar_ft.train.lora import checkpoint_finite, guard_optimizer  # noqa: E402


class FakeRMSNorm(torch.nn.Module):
    def forward(self, x):
        return x


class MLP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.down_proj = torch.nn.Identity()

    def forward(self, x):
        return self.down_proj(x)


class Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.input_layernorm = FakeRMSNorm()
        self.mlp = MLP()

    def forward(self, x):
        return self.mlp(self.input_layernorm(x))


def test_guards_clamp_fp16_inf_and_leave_normal_values():
    m = torch.nn.Sequential(Layer())
    assert add_fp16_guards(m) == 3                      # norm, mlp, mlp.down_proj
    assert add_fp16_guards(m) == 0                      # idempotent
    x = torch.tensor([1.5, -2.0, float("inf"), -float("inf")], dtype=torch.float16)
    y = m(x)
    assert torch.isfinite(y).all()
    assert y[0] == 1.5 and y[1] == -2.0 and y[2] == torch.tensor(FP16_LIMIT, dtype=torch.float16)
    big = torch.tensor([1e30], dtype=torch.float32)
    assert m(big)[0] == 1e30                            # fp32 is never clamped


def test_optimizer_guard_skips_nonfinite_steps_and_works_with_schedulers():
    p = torch.nn.Parameter(torch.ones(3))
    owner = types.SimpleNamespace(last_step_skipped=False, nonfinite_skips=0)
    opt = guard_optimizer(torch.optim.AdamW([p], lr=0.1), owner)
    torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)     # wraps opt.step: needs a bound method
    p.grad = torch.tensor([1.0, float("nan"), 1.0])
    opt.step()
    assert torch.equal(p.data, torch.ones(3)) and owner.nonfinite_skips == 1
    assert owner.last_step_skipped
    p.grad = torch.ones(3)
    opt.step()
    assert (p.data < 1).all() and not owner.last_step_skipped


def test_nonfinite_params_and_checkpoint_check(tmp_path):
    from safetensors.torch import save_file
    lin = torch.nn.Linear(2, 2)
    assert nonfinite_params(lin) == []
    with torch.no_grad():
        lin.weight[0, 0] = float("nan")
    assert nonfinite_params(lin) == ["weight"]
    save_file({"a": torch.ones(2)}, str(tmp_path / "adapter_model.safetensors"))
    assert checkpoint_finite(tmp_path)
    save_file({"a": torch.tensor([1.0, float("nan")])}, str(tmp_path / "adapter_model.safetensors"))
    assert not checkpoint_finite(tmp_path)
