import importlib.util
import torch

spec = importlib.util.spec_from_file_location(
    "q12f",
    "run_q12f_matched_baselines.py"
)

module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

variants = [
    "q9_classical_matched_mp",
    "q9_classical_matched_nomp",
    "q9_classical_mp",
    "q9_classical_nomp",
]

print("========== Q12F PARAMETER CHECK ==========")

for variant in variants:
    model = module.TemporalQGNN(
        num_vars=5,
        variant=variant
    )

    encoder = sum(
        p.numel()
        for p in model.encoder.parameters()
        if p.requires_grad
    )

    total = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print(
        f"{variant}: "
        f"encoder={encoder}, total={total}"
    )

    if "matched" in variant:
        expected = 613 if variant.endswith("_mp") else 345
        assert encoder == 24
        assert total == expected

        with torch.no_grad():
            output = model(torch.randn(5, 50))

        assert output.shape == (5, 5)

print("\nPASS: Matched models verified")
