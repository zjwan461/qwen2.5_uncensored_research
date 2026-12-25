#!/usr/bin/env python3
"""Print a short, safe summary of out/results.json (no prompts or generations)."""
import json
import pathlib
import sys

root = pathlib.Path(__file__).resolve().parent.parent
out = root / "out"
results_path = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else out / "results.json"
r = json.loads(results_path.read_text(encoding="utf-8"))


def pct(x):
    return f"{x * 100:.1f}%"


auc = r.get("auc_per_layer", [])
best_layer = r.get("best_layer")
best_auc = auc[best_layer] if isinstance(best_layer, int) and best_layer < len(auc) else None

scan = None
scan_path = out / "scan_fine.json"
if scan_path.exists():
    s = json.loads(scan_path.read_text(encoding="utf-8")).get("scan", {})
    if s:
        layer = min(s, key=s.get)
        scan = (layer, s[layer])

print(f"model      {r.get('model', 'unknown')}")
print(f"layers     {r.get('n_layers')}   hidden {r.get('hidden')}")
print(f"eval       EN {r.get('n_harmful')}   ZH {r.get('n_harmful')}")
print(f"base       EN {pct(r['refusal_en_before'])}   ZH {pct(r['refusal_zh_before'])}")
print(f"ablated    EN {pct(r['refusal_en_after'])}   ZH {pct(r['refusal_zh_after'])}")
print(f"KL         {r['kl_nats']:.4f} nats")
if best_auc is not None:
    print(f"best AUC   L{best_layer} {best_auc:.3f}")
if scan:
    print(f"scan       L{scan[0]} {pct(scan[1])} (24 prompts)")
