import torch
import run_q9_ordered_mp as q9

print("========== Q9 MODULE INSPECTION ==========")
print("Model classes:")
for name in dir(q9):
    obj = getattr(q9, name)
    if isinstance(obj, type) and issubclass(obj, torch.nn.Module):
        print(name)

print("\nQuantum encoder classes:")
for name in dir(q9):
    if "Quantum" in name or "Message" in name:
        print(name)
