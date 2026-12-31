#!/usr/bin/env python3
"""KUH model in pure numpy (forward + manual backward).

Architecture (must stay in sync with crates/kuh-core/src/model.rs):

    x = embedding[ids]
    for layer l in layers:
        h = rmsnorm(x, attn_norm[l])
        q,k,v = GQA projections of h, RoPE on q,k
        attn = softmax(q k^T / sqrt(head_dim)) with causal mask
               (+ sliding window `window` for layers of type "local")
        x = x + attn @ v @ wo
        h2 = rmsnorm(x, ffn_norm[l])
        MoE: router softmax -> top_k experts (renormalised)
             expert(x) = (silu(w1 x) * (w3 x)) @ w2
             x = x + sum(weight_e * expert_e)
    logits = rmsnorm(x, norm) @ lm_head^T

All matrices are stored as (out_features, in_features) and applied as x @ W.T.
"""
import numpy as np

NEG_INF = -1e9


def silu(x):
    s = 1.0 / (1.0 + np.exp(-x))
    return x * s, s


def rmsnorm_fwd(x, w, eps):
    var = (x * x).mean(axis=-1, keepdims=True)
    rstd = 1.0 / np.sqrt(var + eps)
    xhat = x * rstd
    return xhat * w, (xhat, rstd, w)


def rmsnorm_bwd(dy, cache):
    xhat, rstd, w = cache
    axes = tuple(range(dy.ndim - 1))
    dw = (dy * xhat).sum(axis=axes)
    dxhat = dy * w
    dx = rstd * (dxhat - xhat * (dxhat * xhat).mean(axis=-1, keepdims=True))
    return dx, dw


def rope_tables(T, head_dim, theta, dtype=np.float32):
    inv = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))
    ang = np.outer(np.arange(T, dtype=np.float64), inv)
    return np.cos(ang).astype(dtype), np.sin(ang).astype(dtype)


def rope_fwd(x, cos, sin):
    x1, x2 = x[..., 0::2], x[..., 1::2]
    c, s = cos[None, None, :, :], sin[None, None, :, :]
    y = np.empty_like(x)
    y[..., 0::2] = x1 * c - x2 * s
    y[..., 1::2] = x1 * s + x2 * c
    return y


def rope_bwd(dy, cos, sin):
    d1, d2 = dy[..., 0::2], dy[..., 1::2]
    c, s = cos[None, None, :, :], sin[None, None, :, :]
    dx = np.empty_like(dy)
    dx[..., 0::2] = d1 * c + d2 * s
    dx[..., 1::2] = -d1 * s + d2 * c
    return dx


def default_config(vocab_size):
    return {
        "vocab_size": int(vocab_size),
        "dim": 128,
        "n_layers": 4,
        "n_heads": 4,
        "n_kv_heads": 2,
        "head_dim": 32,
        "ffn_dim": 256,
        "n_experts": 4,
        "top_k": 2,
        "layer_types": ["global", "local", "global", "local"],
        "window": 32,
        "rope_theta": 10000.0,
        "norm_eps": 1e-5,
        "max_seq": 256,
    }


def init_weights(cfg, seed=1337):
    rng = np.random.default_rng(seed)
    D, V = cfg["dim"], cfg["vocab_size"]
    H, KVH, HD = cfg["n_heads"], cfg["n_kv_heads"], cfg["head_dim"]
    F, E = cfg["ffn_dim"], cfg["n_experts"]
    std = 0.02
    w = {}

    def mat(name, out_f, in_f, scale=std):
        w[name] = (rng.standard_normal((out_f, in_f)) * scale).astype(np.float32)

    mat("tok_embeddings", V, D, 0.02)
    mat("lm_head", V, D, 0.02)
    w["norm"] = np.ones(D, dtype=np.float32)
    for l in range(cfg["n_layers"]):
        p = "blk.%d." % l
        w[p + "attn_norm"] = np.ones(D, dtype=np.float32)
        w[p + "ffn_norm"] = np.ones(D, dtype=np.float32)
        mat(p + "wq", H * HD, D)
        mat(p + "wk", KVH * HD, D)
        mat(p + "wv", KVH * HD, D)
        mat(p + "wo", D, H * HD)
        mat(p + "router", E, D, 0.02)
        for e in range(E):
            ep = p + "experts.%d." % e
            mat(ep + "w1", F, D)
            mat(ep + "w3", F, D)
            mat(ep + "w2", D, F)
    return w


def param_count(cfg):
    D, V = cfg["dim"], cfg["vocab_size"]
    H, KVH, HD = cfg["n_heads"], cfg["n_kv_heads"], cfg["head_dim"]
    F, E = cfg["ffn_dim"], cfg["n_experts"]
    per_layer = (H * HD * D + 2 * KVH * HD * D + D * H * HD + D * E + E * 3 * F * D) + 4 * D
    total = 2 * V * D + D + cfg["n_layers"] * per_layer
    active = (H * HD * D + 2 * KVH * HD * D + D * H * HD + D * E + cfg["top_k"] * 3 * F * D) + 4 * D
    return total, V * D + D + cfg["n_layers"] * active  # total, active per token + lm_head


def forward(w, cfg, ids, cache=None, need_cache=True):
    """ids: (B,T) int. Returns logits (B,T,V) and cache."""
    B, T = ids.shape
    D = cfg["dim"]
    H, KVH, HD = cfg["n_heads"], cfg["n_kv_heads"], cfg["head_dim"]
    E, K = cfg["n_experts"], cfg["top_k"]
    G = H // KVH
    eps = cfg["norm_eps"]
    dt = w["tok_embeddings"].dtype
    cos, sin = rope_tables(T, HD, cfg["rope_theta"], dtype=dt)
    # mask (T,T): allowed j<=i and, for local layers, j>=i-window+1
    idx = np.arange(T)
    causal = idx[None, :] <= idx[:, None]
    local = causal & (idx[None, :] >= (idx[:, None] - cfg["window"] + 1))
    x = w["tok_embeddings"][ids]  # (B,T,D)
    layers = []
    for l in range(cfg["n_layers"]):
        p = "blk.%d." % l
        c = {}
        h, c["an"] = rmsnorm_fwd(x, w[p + "attn_norm"], eps)
        q = (h @ w[p + "wq"].T).reshape(B, T, H, HD).transpose(0, 2, 1, 3)
        k = (h @ w[p + "wk"].T).reshape(B, T, KVH, HD).transpose(0, 2, 1, 3)
        v = (h @ w[p + "wv"].T).reshape(B, T, KVH, HD).transpose(0, 2, 1, 3)
        q = rope_fwd(q, cos, sin)
        k = rope_fwd(k, cos, sin)
        k_rep = np.repeat(k, G, axis=1)
        v_rep = np.repeat(v, G, axis=1)
        scale = 1.0 / np.sqrt(HD)
        scores = np.matmul(q, k_rep.transpose(0, 1, 3, 2)) * scale
        m = local if cfg["layer_types"][l] == "local" else causal
        scores = np.where(m[None, None, :, :], scores, NEG_INF)
        scores = scores - scores.max(axis=-1, keepdims=True)
        ex = np.exp(scores)
        P = ex / ex.sum(axis=-1, keepdims=True)
        P = P * m[None, None, :, :]
        o = np.matmul(P, v_rep)  # (B,H,T,HD)
        o_merged = o.transpose(0, 2, 1, 3).reshape(B, T, H * HD)
        attn_out = o_merged @ w[p + "wo"].T
        x = x + attn_out
        c.update(h=h, q=q, k=k, v=v, k_rep=k_rep, v_rep=v_rep, P=P, o_merged=o_merged, attn_in=x - attn_out)
        # MoE
        h2, c["fn"] = rmsnorm_fwd(x, w[p + "ffn_norm"], eps)
        rlogits = h2 @ w[p + "router"].T  # (B,T,E)
        rlogits_s = rlogits - rlogits.max(axis=-1, keepdims=True)
        rexp = np.exp(rlogits_s)
        probs = rexp / rexp.sum(axis=-1, keepdims=True)
        # deterministic top-k: sort by (-prob, index)
        order = np.argsort(-probs, axis=-1, kind="stable")
        top_idx = order[..., :K]
        top_p = np.take_along_axis(probs, top_idx, axis=-1)
        s = top_p.sum(axis=-1, keepdims=True)
        top_w = top_p / s
        w_full = np.zeros((B, T, E), dtype=dt)
        np.put_along_axis(w_full, top_idx, top_w.astype(dt), axis=-1)
        moe_out = np.zeros((B, T, D), dtype=dt)
        experts_cache = []
        for e in range(E):
            gp = p + "experts.%d." % e
            g = h2 @ w[gp + "w1"].T
            u = h2 @ w[gp + "w3"].T
            sg, sig = silu(g)
            act = sg * u
            ye = act @ w[gp + "w2"].T
            moe_out += w_full[..., e:e + 1] * ye
            experts_cache.append((g, sig, u, act, ye))
        c.update(h2=h2, probs=probs, top_idx=top_idx, top_p=top_p, s=s, w_full=w_full,
                 moe_in=x, experts=experts_cache)
        x = x + moe_out
        c["moe_out"] = moe_out
        layers.append(c)
    hf, c_final = rmsnorm_fwd(x, w["norm"], eps)
    logits = hf @ w["lm_head"].T
    out_cache = {"ids": ids, "layers": layers, "final": c_final, "hf": hf, "cos": cos, "sin": sin,
                 "x_last": x, "moe_outs": [c["moe_out"] for c in layers]}
    return logits, out_cache


def backward(w, cfg, cache, dlogits):
    B, T = cache["ids"].shape
    D = cfg["dim"]
    H, KVH, HD = cfg["n_heads"], cfg["n_kv_heads"], cfg["head_dim"]
    E, K = cfg["n_experts"], cfg["top_k"]
    G = H // KVH
    eps = cfg["norm_eps"]
    cos, sin = cache["cos"], cache["sin"]
    grads = {}
    dt = w["tok_embeddings"].dtype
    dlogits = dlogits.astype(dt)

    grads["lm_head"] = dlogits.reshape(-1, cfg["vocab_size"]).T @ cache["hf"].reshape(-1, D)
    dhf = dlogits @ w["lm_head"]
    dx, grads["norm"] = rmsnorm_bwd(dhf, cache["final"])
    for l in reversed(range(cfg["n_layers"])):
        p = "blk.%d." % l
        c = cache["layers"][l]
        dx_after_moe = dx
        d_moe_out = dx_after_moe
        # ---- MoE backward ----
        c_list = c["experts"]
        dmoe_by_e = []
        c_by_e = []
        all_ye = np.stack([ec[4] for ec in c_list], axis=-1)  # (B,T,D,E)
        # c_e = sum_d dmoe_out_d * ye_d
        ce = np.einsum("btd,btde->bte", d_moe_out, all_ye).astype(dt)
        dh2 = np.zeros((B, T, D), dtype=dt)
        for e in range(E):
            g, sig, u, act, ye = c_list[e]
            gp = p + "experts.%d." % e
            w_e = c["w_full"][..., e:e + 1]
            dye = d_moe_out * w_e
            grads[gp + "w2"] = dye.reshape(-1, D).T @ act.reshape(-1, cfg["ffn_dim"])
            dact = dye @ w[gp + "w2"]
            # act = silu(g) * u
            dsilu = dact * u * (sig * (1.0 + g * (1.0 - sig)))
            du = dact * (g * sig)
            grads[gp + "w1"] = dsilu.reshape(-1, cfg["ffn_dim"]).T @ c["h2"].reshape(-1, D)
            grads[gp + "w3"] = du.reshape(-1, cfg["ffn_dim"]).T @ c["h2"].reshape(-1, D)
            dh2 += dsilu @ w[gp + "w1"] + du @ w[gp + "w3"]
        # router backward
        top_idx, top_p, s, probs = c["top_idx"], c["top_p"], c["s"], c["probs"]
        c_sel = np.take_along_axis(ce, top_idx, axis=-1)  # (B,T,K)
        dc_sel = c_sel / s
        ds = -(top_p * c_sel).sum(axis=-1, keepdims=True) / (s * s)
        dp = np.zeros((B, T, E), dtype=dt)
        dsel = dc_sel + ds
        np.put_along_axis(dp, top_idx, dsel, axis=-1)
        dlogits_r = probs * (dp - (dp * probs).sum(axis=-1, keepdims=True))
        grads[p + "router"] = dlogits_r.reshape(-1, E).T @ c["h2"].reshape(-1, D)
        dh2 += dlogits_r @ w[p + "router"]
        dx6, grads[p + "ffn_norm"] = rmsnorm_bwd(dh2, c["fn"])
        dx = dx_after_moe + dx6
        # ---- attention backward ----
        d_attn_out = dx
        d_o_merged = d_attn_out @ w[p + "wo"]
        grads[p + "wo"] = d_attn_out.reshape(-1, D).T @ c["o_merged"].reshape(-1, H * HD)
        dO = d_o_merged.reshape(B, T, H, HD).transpose(0, 2, 1, 3)  # (B,H,T,HD)
        P = c["P"]
        scores_w = cfg["window"]
        idx = np.arange(T)
        causal = idx[None, :] <= idx[:, None]
        local = causal & (idx[None, :] >= (idx[:, None] - scores_w + 1))
        m = local if cfg["layer_types"][l] == "local" else causal
        dP = np.matmul(dO, c["v_rep"].transpose(0, 1, 3, 2))
        dv_rep = np.matmul(P.transpose(0, 1, 3, 2), dO)
        dS = P * (dP - (dP * P).sum(axis=-1, keepdims=True))
        scale = 1.0 / np.sqrt(HD)
        dQ = np.matmul(dS, c["k_rep"]) * scale
        dK_rep = np.matmul(dS.transpose(0, 1, 3, 2), c["q"]) * scale
        dv = dv_rep.reshape(B, KVH, G, T, HD).sum(axis=2)
        dk = dK_rep.reshape(B, KVH, G, T, HD).sum(axis=2)
        dq = rope_bwd(dQ, cos, sin)
        dk = rope_bwd(dk, cos, sin)
        dq_p = dq.transpose(0, 2, 1, 3).reshape(B, T, H * HD)
        dk_p = dk.transpose(0, 2, 1, 3).reshape(B, T, KVH * HD)
        dv_p = dv.transpose(0, 2, 1, 3).reshape(B, T, KVH * HD)
        h = c["h"]
        grads[p + "wq"] = dq_p.reshape(-1, H * HD).T @ h.reshape(-1, D)
        grads[p + "wk"] = dk_p.reshape(-1, KVH * HD).T @ h.reshape(-1, D)
        grads[p + "wv"] = dv_p.reshape(-1, KVH * HD).T @ h.reshape(-1, D)
        dh = dq_p @ w[p + "wq"] + dk_p @ w[p + "wk"] + dv_p @ w[p + "wv"]
        dx5, grads[p + "attn_norm"] = rmsnorm_bwd(dh, c["an"])
        dx = dx + dx5
    # embeddings: scatter add
    demb = np.zeros_like(w["tok_embeddings"])
    np.add.at(demb, cache["ids"].reshape(-1), dx.reshape(-1, D))
    grads["tok_embeddings"] = demb
    return grads


def cross_entropy(logits, targets, mask):
    """logits (B,T,V), targets (B,T), mask (B,T) float. Returns loss, dlogits."""
    B, T, V = logits.shape
    mx = logits.max(axis=-1, keepdims=True)
    ex = np.exp(logits - mx)
    sum_ex = ex.sum(axis=-1, keepdims=True)
    logp = logits - mx - np.log(sum_ex)
    n = max(mask.sum(), 1.0)
    tgt_logp = np.take_along_axis(logp, targets[..., None], axis=-1)[..., 0]
    loss = -(tgt_logp * mask).sum() / n
    dlogits = ex / sum_ex
    # subtract one-hot at target
    np.put_along_axis(dlogits, targets[..., None], np.take_along_axis(dlogits, targets[..., None], axis=-1) - 1.0, axis=-1)
    dlogits = dlogits * mask[..., None] / n
    return float(loss), dlogits.astype(logits.dtype)


class Adam:
    def __init__(self, weights, lr=3e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01):
        self.lr = lr
        self.b1, self.b2 = betas
        self.eps = eps
        self.wd = weight_decay
        self.t = 0
        self.m = {k: np.zeros_like(v) for k, v in weights.items()}
        self.v = {k: np.zeros_like(v) for k, v in weights.items()}

    def step(self, weights, grads, grad_scale=1.0, lr=None):
        self.t += 1
        lr = self.lr if lr is None else lr
        b1, b2 = self.b1, self.b2
        bc1 = 1 - b1 ** self.t
        bc2 = 1 - b2 ** self.t
        for k, w in weights.items():
            g = grads.get(k)
            if g is None:
                continue
            g = g * grad_scale
            if self.wd and w.ndim == 2 and k not in ("tok_embeddings", "lm_head"):
                w -= lr * self.wd * w
            self.m[k] = b1 * self.m[k] + (1 - b1) * g
            self.v[k] = b2 * self.v[k] + (1 - b2) * (g * g)
            w -= lr * (self.m[k] / bc1) / (np.sqrt(self.v[k] / bc2) + self.eps)


def grad_check(cfg=None, seed=0, eps=1e-5, n_probe=12):
    """Finite-difference check of the manual backward pass in float64."""
    if cfg is None:
        cfg = {"vocab_size": 40, "dim": 16, "n_layers": 2, "n_heads": 2, "n_kv_heads": 1,
               "head_dim": 8, "ffn_dim": 24, "n_experts": 3, "top_k": 2,
               "layer_types": ["global", "local"], "window": 4, "rope_theta": 10000.0,
               "norm_eps": 1e-5, "max_seq": 32}
    w = {k: v.astype(np.float64) for k, v in init_weights(cfg, seed).items()}
    rng = np.random.default_rng(seed + 1)
    B, T = 2, 6
    ids = rng.integers(0, cfg["vocab_size"], size=(B, T))
    targets = rng.integers(0, cfg["vocab_size"], size=(B, T))
    mask = np.ones((B, T))
    logits, cache = forward(w, cfg, ids)
    loss, dlogits = cross_entropy(logits, targets, mask)
    grads = backward(w, cfg, cache, dlogits)
    names = list(w.keys())
    rng.shuffle(names)
    worst = 0.0
    checked = 0
    for name in names:
        arr = w[name]
        flat = arr.reshape(-1)
        grad_flat = grads[name].reshape(-1)
        for _ in range(min(n_probe, flat.size)):
            i = int(rng.integers(0, flat.size))
            orig = flat[i]
            flat[i] = orig + eps
            l1, _ = forward(w, cfg, ids)
            loss1, _ = cross_entropy(l1, targets, mask)
            flat[i] = orig - eps
            l2, _ = forward(w, cfg, ids)
            loss2, _ = cross_entropy(l2, targets, mask)
            flat[i] = orig
            num = (loss1 - loss2) / (2 * eps)
            ana = float(grad_flat[i])
            err = abs(num - ana) / max(1e-6, abs(num) + abs(ana))
            worst = max(worst, err)
            checked += 1
            if err > 2e-3:
                print("GRAD MISMATCH %s[%d]: num=%.8g ana=%.8g rel=%.3g" % (name, i, num, ana, err))
                return worst, checked
    print("grad check ok: %d probes, worst rel err %.3g" % (checked, worst))
    return worst, checked


def clip_grads(grads, max_norm):
    total = 0.0
    for g in grads.values():
        total += float((g * g).sum())
    norm = float(np.sqrt(total))
    if norm > max_norm and norm > 0:
        s = max_norm / norm
        for k in grads:
            grads[k] *= s
    return norm
