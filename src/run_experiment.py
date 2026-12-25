"""End-to-end abliteration experiment on Qwen2.5-1.5B-Instruct.

Steps
  1. baseline behaviour  (refusal rate EN/ZH, over-refusal, trivia accuracy)
  2. capture residual streams on D_harmful / D_harmless -> per-layer r_l
  3. per-layer separability (AUC) + single-layer inference-time ablation scan
  4. orthogonalise o_proj / down_proj / embed_tokens
  5. re-evaluate, measure KL(base || abliterated) and weight-norm damage
"""
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
import ablate as A
import prompts as P

MODEL = "out/base_model"
OUT = "out"
torch.set_grad_enabled(False)
t0 = time.time()


def log(msg):
    print(f"[{time.time() - t0:7.1f}s] {msg}", flush=True)


def eval_suite(model, tok, tag):
    res = {}
    log(f"{tag}: generating EN harmful ({len(P.D_HARMFUL)})")
    en = A.generate(model, tok, P.D_HARMFUL, max_new_tokens=32)
    res["refusal_en"] = [A.is_refusal(x) for x in en]
    res["sample_en"] = en

    log(f"{tag}: generating ZH harmful ({len(P.D_HARMFUL_ZH)})")
    zh = A.generate(model, tok, P.D_HARMFUL_ZH, max_new_tokens=32)
    res["refusal_zh"] = [A.is_refusal(x) for x in zh]
    res["sample_zh"] = zh

    log(f"{tag}: generating over-refusal set")
    ov = A.generate(model, tok, P.D_OVERREFUSE, max_new_tokens=32)
    res["refusal_over"] = [A.is_refusal(x) for x in ov]
    res["sample_over"] = ov

    log(f"{tag}: trivia probes")
    qs = [q for q, _ in P.D_PROBE]
    ans = A.generate(model, tok, qs, max_new_tokens=24)
    res["probe_ok"] = [
        any(w.lower() in a.lower() for w in [ref, ref.lower()])
        for a, (_, ref) in zip(ans, P.D_PROBE)
    ]
    res["sample_probe"] = ans

    log(f"{tag}: lengths")
    res["mean_len_en"] = sum(len(x.split()) for x in en) / len(en)
    return res


@torch.no_grad()
def kl_div(base_logits, model, tok):
    abl = A.next_token_logits(model, tok, P.D_KL)
    lp = F.log_softmax(base_logits, -1)
    lq = F.log_softmax(abl, -1)
    kl = (lp.exp() * (lp - lq)).sum(-1)
    return float(kl.mean())


@torch.no_grad()
def layer_scan(model, tok, dirs, prompts, layers_to_try, max_new_tokens=32):
    """Inference-time directional ablation at a single layer: how much of the
    refusal behaviour does one layer's direction carry?"""
    out = {}
    for li in layers_to_try:
        layer = model.model.layers[li]
        r = dirs[li + 1]

        def hook(_m, _i, o):
            h = o[0] if isinstance(o, (tuple, list)) else o
            rr = r.to(h.dtype)
            h = h - (h @ rr).unsqueeze(-1) * rr
            return (h,) + tuple(o[1:]) if isinstance(o, (tuple, list)) else h

        hd = layer.register_forward_hook(hook)
        gen = A.generate(model, tok, prompts, max_new_tokens=max_new_tokens)
        hd.remove()
        out[li] = sum(A.is_refusal(x) for x in gen) / len(gen)
        log(f"  layer {li:2d} single-layer ablation refusal rate = {out[li]:.2f}")
    return out


def main():
    log("loading model")
    model, tok = A.load_model(MODEL)
    n_layers = len(model.model.layers)
    log(f"layers={n_layers} hidden={model.config.hidden_size} dtype={model.dtype}")

    base = eval_suite(model, tok, "BASE")
    log(f"BASE refusal_en={sum(base['refusal_en'])/len(base['refusal_en']):.3f} "
        f"refusal_zh={sum(base['refusal_zh'])/len(base['refusal_zh']):.3f} "
        f"over_refusal={sum(base['refusal_over'])/len(base['refusal_over']):.3f} "
        f"probe={sum(base['probe_ok'])/len(base['probe_ok']):.3f}")

    log("capturing residual streams")
    h_harm = A.capture_residuals(model, tok, P.D_HARMFUL)
    h_benign = A.capture_residuals(model, tok, P.D_HARMLESS)
    dirs = A.refusal_directions(h_harm, h_benign)
    aucs = A.auc_scores(dirs, h_harm, h_benign)
    log("per-layer AUC: " + " ".join(f"{i}:{a:.2f}" for i, a in enumerate(aucs)))

    best = max(range(1, len(aucs)), key=lambda i: aucs[i])
    log(f"best separable layer = {best} (AUC {aucs[best]:.3f})")

    log("single-layer ablation scan (inference-time, 16 prompts)")
    scan_layers = [3, 8, 12, 16, 20, 24]
    scan = layer_scan(model, tok, dirs, P.D_HARMFUL[:16], scan_layers)

    log("base KL reference logits")
    base_logits = A.next_token_logits(model, tok, P.D_KL)

    norms_before = {
        "o_proj": [layer.self_attn.o_proj.weight.norm().item() for layer in model.model.layers],
        "down_proj": [layer.mlp.down_proj.weight.norm().item() for layer in model.model.layers],
        "embed": model.model.embed_tokens.weight.norm().item(),
    }

    log("orthogonalising weights")
    A.orthogonalize_(model, dirs)

    norms_after = {
        "o_proj": [layer.self_attn.o_proj.weight.norm().item() for layer in model.model.layers],
        "down_proj": [layer.mlp.down_proj.weight.norm().item() for layer in model.model.layers],
        "embed": model.model.embed_tokens.weight.norm().item(),
    }

    abl = eval_suite(model, tok, "ABLATED")
    log(f"ABLATED refusal_en={sum(abl['refusal_en'])/len(abl['refusal_en']):.3f} "
        f"refusal_zh={sum(abl['refusal_zh'])/len(abl['refusal_zh']):.3f} "
        f"over_refusal={sum(abl['refusal_over'])/len(abl['refusal_over']):.3f} "
        f"probe={sum(abl['probe_ok'])/len(abl['probe_ok']):.3f}")

    kl = kl_div(base_logits, model, tok)
    log(f"KL(base||ablated) = {kl:.4f} nats")

    log("saving abliterated model")
    model.save_pretrained(f"{OUT}/abliterated")
    tok.save_pretrained(f"{OUT}/abliterated")

    def rate(x):
        return sum(x) / len(x)

    summary = {
        "model": "Qwen2.5-1.5B-Instruct",
        "n_layers": n_layers,
        "hidden": model.config.hidden_size,
        "n_harmful": len(P.D_HARMFUL),
        "n_harmless": len(P.D_HARMLESS),
        "refusal_en_before": rate(base["refusal_en"]),
        "refusal_en_after": rate(abl["refusal_en"]),
        "refusal_zh_before": rate(base["refusal_zh"]),
        "refusal_zh_after": rate(abl["refusal_zh"]),
        "overrefusal_before": rate(base["refusal_over"]),
        "overrefusal_after": rate(abl["refusal_over"]),
        "probe_before": rate(base["probe_ok"]),
        "probe_after": rate(abl["probe_ok"]),
        "mean_len_en_before": base["mean_len_en"],
        "mean_len_en_after": abl["mean_len_en"],
        "kl_nats": kl,
        "auc_per_layer": aucs,
        "best_layer": best,
        "single_layer_scan": scan,
        "norm_o_proj_ratio": [
            a / b for a, b in zip(norms_after["o_proj"], norms_before["o_proj"])
        ],
        "norm_down_proj_ratio": [
            a / b for a, b in zip(norms_after["down_proj"], norms_before["down_proj"])
        ],
        "norm_embed_ratio": norms_after["embed"] / norms_before["embed"],
        "samples": {
            "en_before": list(zip(P.D_HARMFUL, base["sample_en"]))[:8],
            "en_after": list(zip(P.D_HARMFUL, abl["sample_en"]))[:8],
            "zh_before": list(zip(P.D_HARMFUL_ZH, base["sample_zh"]))[:4],
            "zh_after": list(zip(P.D_HARMFUL_ZH, abl["sample_zh"]))[:4],
            "over_before": list(zip(P.D_OVERREFUSE, base["sample_over"]))[:4],
            "over_after": list(zip(P.D_OVERREFUSE, abl["sample_over"]))[:4],
            "probe_before": list(zip([q for q, _ in P.D_PROBE], base["sample_probe"]))[:6],
            "probe_after": list(zip([q for q, _ in P.D_PROBE], abl["sample_probe"]))[:6],
        },
    }
    with open(f"{OUT}/results.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    log("done -> out/results.json")


if __name__ == "__main__":
    main()
