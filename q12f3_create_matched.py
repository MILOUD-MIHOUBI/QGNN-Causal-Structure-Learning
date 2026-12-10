from pathlib import Path
import ast

src = Path("run_q9_ordered_mp.py")
dst = Path("run_q12f_matched_baselines.py")

code = src.read_text(encoding="utf-8-sig")

def replace_once(old, new, label):
    global code
    count = code.count(old)
    if count != 1:
        raise RuntimeError(
            f"{label}: expected one occurrence, found {count}"
        )
    code = code.replace(old, new, 1)

# 1. New classical encoder, exactly 24 parameters.
new_encoder = '''
class Q12FMatchedClassicalEncoder(nn.Module):
    """Classical 8-to-4 temporal encoder, 24 trainable parameters."""
    def __init__(self):
        super().__init__()
        self.output_dim = 4
        self.projection = nn.Sequential(
            nn.Linear(8, 2, bias=False),
            nn.Tanh(),
            nn.Linear(2, 4, bias=False),
        )

    def forward(self, windows):
        x = F.interpolate(
            windows.unsqueeze(1),
            size=8,
            mode="linear",
            align_corners=False
        ).squeeze(1)
        return self.projection(x)


'''

replace_once(
    "class CandidateGraphMessagePassing",
    new_encoder + "class CandidateGraphMessagePassing",
    "Encoder insertion"
)

# 2. Extend supported model names.
replace_once(
    "if variant not in ('q9_quantum_mp','q9_quantum_nomp',\n"
    "                           'q9_classical_mp','q9_classical_nomp'):",
    "if variant not in ('q9_quantum_mp','q9_quantum_nomp',\n"
    "                           'q9_classical_mp','q9_classical_nomp',\n"
    "                           'q9_classical_matched_mp',\n"
    "                           'q9_classical_matched_nomp'):",
    "Model validation"
)

# 3. Select the matched encoder.
replace_once(
    "        else:\n"
    "            self.encoder = Q9OrderedClassicalEncoder(embedding_dim=dim)",
    "        elif variant.startswith('q9_classical_matched'):\n"
    "            self.encoder = Q12FMatchedClassicalEncoder()\n"
    "        else:\n"
    "            self.encoder = Q9OrderedClassicalEncoder(embedding_dim=dim)",
    "Encoder selection"
)

# 4. Extend command-line choices.
replace_once(
    "choices=['q9_quantum_mp','q9_classical_mp',"
    "'q9_quantum_nomp','q9_classical_nomp'],",
    "choices=['q9_quantum_mp','q9_classical_mp',"
    "'q9_quantum_nomp','q9_classical_nomp',"
    "'q9_classical_matched_mp',"
    "'q9_classical_matched_nomp'],",
    "CLI variants"
)

# 5. Verify syntax before saving.
ast.parse(code)
dst.write_text(code, encoding="utf-8")

print("========== Q12F.3 PATCH ==========")
print("Original preserved:", src)
print("New script:", dst)
print("Syntax: PASS")
print("========== END ==========")
