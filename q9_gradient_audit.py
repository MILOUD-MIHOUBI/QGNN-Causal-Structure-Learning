import torch
import torch.nn.functional as F
from run_q9_ordered_mp import TemporalQGNN

torch.manual_seed(11)

print("========== Q9 GRADIENT AUDIT ==========")

# Petit graphe synthetique de 5 variables
n = 5
windows = torch.randn(n, 50)

labels = torch.tensor([
    [0, 1, 0, 0, 0],
    [0, 0, 1, 0, 0],
    [0, 0, 0, 1, 0],
    [1, 0, 0, 0, 0],
    [0, 0, 0, 0, 0],
], dtype=torch.float32)

mask = ~torch.eye(n, dtype=torch.bool)

variants = [
    "q9_quantum_mp",
    "q9_quantum_nomp",
]

for variant in variants:
    print("\nMODEL:", variant, flush=True)

    model = TemporalQGNN(
        num_vars=n,
        variant=variant
    )

    optimizer = torch.optim.Adam(
        model.parameters(), lr=0.003
    )

    before = {
        name: p.detach().clone()
        for name, p in model.named_parameters()
    }

    optimizer.zero_grad()

    logits = model(windows)
    loss = F.binary_cross_entropy_with_logits(
        logits[mask], labels[mask]
    )

    if not torch.isfinite(loss):
        raise RuntimeError("Non-finite loss")

    loss.backward()

    encoder_grad = 0.0
    mp_grad = 0.0

    for name, p in model.named_parameters():
        if p.grad is None:
            continue

        if not torch.isfinite(p.grad).all():
            raise RuntimeError(
                "Non-finite gradient: " + name
            )

        norm = p.grad.detach().abs().sum().item()

        if name.startswith("encoder."):
            encoder_grad += norm

        if name.startswith("message_passing."):
            mp_grad += norm

    optimizer.step()

    encoder_change = 0.0
    mp_change = 0.0

    for name, p in model.named_parameters():
        change = (
            p.detach() - before[name]
        ).abs().sum().item()

        if name.startswith("encoder."):
            encoder_change += change

        if name.startswith("message_passing."):
            mp_change += change

    print("Loss:", round(loss.item(), 6))
    print("Encoder gradient:", encoder_grad)
    print("Encoder update:", encoder_change)
    print("Message passing gradient:", mp_grad)
    print("Message passing update:", mp_change)

    if encoder_grad <= 1e-12:
        raise RuntimeError(
            "Encoder gradient missing"
        )

    if encoder_change <= 0:
        raise RuntimeError(
            "Encoder parameters not updated"
        )

    if variant.endswith("_mp"):
        if mp_grad <= 1e-12:
            raise RuntimeError(
                "Message passing gradient missing"
            )

        if mp_change <= 0:
            raise RuntimeError(
                "Message passing not updated"
            )

    print("PASS:", variant, flush=True)

print("\nQ9 GRADIENT AUDIT PASSED")
