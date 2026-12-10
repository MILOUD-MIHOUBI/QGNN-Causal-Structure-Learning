import torch
from run_q9_ordered_mp import (
    Q9OrderedQuantumEncoder,
    Q9OrderedClassicalEncoder
)

torch.manual_seed(11)

print("========== Q11 TEMPORAL ORDER AUDIT ==========")

t = torch.linspace(0, 1, 50)

windows = torch.stack([
    torch.sin(7 * t) + 0.3 * t,
    torch.cos(11 * t) - 0.2 * t,
    t**2 + 0.1 * torch.sin(5 * t)
])

for name, model in [
    ("quantum", Q9OrderedQuantumEncoder()),
    ("classical", Q9OrderedClassicalEncoder())
]:
    model.eval()

    with torch.no_grad():
        original = model(windows)
        reversed_time = model(windows.flip(dims=[1]))

    difference = (
        original - reversed_time
    ).abs().max().item()

    print("\nMODEL:", name)
    print("Max temporal reversal difference:", difference)

    if not torch.isfinite(original).all():
        raise RuntimeError("Invalid original output")

    if not torch.isfinite(reversed_time).all():
        raise RuntimeError("Invalid reversed output")

    if difference > 1e-6:
        print("PASS: sensitive to time reversal")
    else:
        print("WARNING: no detected sensitivity")

print("\n========== AUDIT COMPLETE ==========")
