"""Fine-grained single-layer ablation scan (layers 9..19).

Question: is the layer where the refusal direction is *most decodable* the same
layer where ablating it *causally* kills the refusal?  (Spoiler: no.)
"""
import json
import sys

import torch

sys.path.insert(0, "src")
import ablate as A
import prompts as P

torch.set_grad_enabled(False)

model, tok = A.load_model("out/base_model")
H = A.capture_residuals(model, tok, P.D_HARMFUL)
B = A.capture_residuals(model, tok, P.D_HARMLESS)
dirs = A.refusal_directions(H, B)
aucs = A.auc_scores(dirs, H, B)
print("AUC 9..20:", [round(aucs[i], 3) for i in range(10, 21)], flush=True)

prompts = P.D_HARMFUL[:24]
res = {}
for li in range(9, 21):
    layer = model.model.layers[li]
    r = dirs[li + 1]

    def hook(_m, _i, o, r=r):
        h = o[0] if isinstance(o, (tuple, list)) else o
        rr = r.to(h.dtype)
        h = h - (h @ rr).unsqueeze(-1) * rr
        return (h,) + tuple(o[1:]) if isinstance(o, (tuple, list)) else h

    hd = layer.register_forward_hook(hook)
    gen = A.generate(model, tok, prompts, max_new_tokens=32)
    hd.remove()
    res[li] = sum(A.is_refusal(x) for x in gen) / len(gen)
    print(f"layer {li}: refusal {res[li]:.3f}  (AUC {aucs[li+1]:.3f})", flush=True)

json.dump({"scan": res, "auc": aucs}, open("out/scan_fine.json", "w"), indent=2)
print("wrote out/scan_fine.json")
