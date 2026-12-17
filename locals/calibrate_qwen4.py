"""Qwen4-35B-A3B's build with its 3- and 4-bit tensors rounded against what they read (no training).

    python -m locals.convert_qwen4 --calibrate [TEXTS.json] [--out FOLDER]

The build convert_qwen4 makes rounds each group of 64 weights to the nearest of its 8 or 16 levels between the
group's least and largest weight. This one has the same tensors, bits, groups and files, so the model and the
engine read it as they read that one, and other codes, scales and biases in the tensors of the model's 40 layers
that hold 3 or 4 bits: the routed experts, the attention and gated delta projections, the shared experts. (The
8-bit tensors, the n-gram table and the drafting head are as convert_qwen4 makes them.)

The release is still downloaded once, a file at a time. The model is run a layer at a time over the calibration
texts with the release's weights (bfloat16 weights, float32 activations), and in each layer:

* what every such tensor reads is recorded as its second moment H = sum x x^T. A routed expert has a moment of
  its own, over the tokens routed to it, each weighted by the square of its routing weight, and shrunk toward the
  layer's mean (in half the layers some expert reads none of the texts' tokens); an expert's down projection gets the moment of what its
  gate and up projections give it once they are rounded;
* the tensor is rounded a column at a time, each column's error carried to the columns not yet rounded through
  the inverse of H (GPTQ: Frantar et al. 2022, arXiv:2210.17323), 64 columns, one of MLX's groups, at a time. A
  group's scale and bias are the best of six ranges about its middle, and are bfloat16 numbers, as the build
  stores them.

The streams go on with the release's weights, so every layer is calibrated on what the release gives it.

The texts (locals/qwen4_calibration.json: 343 questions with answers, 74,699 tokens in the model's chat template)
are explanations, code, JSON and short tasks. Measured on an M4 Pro with 24 GB (2026-12-17, 24 other prompts, the
replies written by the build at temperature 0 and scored by the release): 93.4% of the reply's tokens are the
release's own first choice, where convert_qwen4's build gives 91.3%; the same tokens a second.

It takes the disk convert_qwen4 takes and about 15 GB more while it runs (the release's three last files wait
until the last layer, and the texts' streams wait on the disk), 11 GB of memory at its peak, and about 100 s a
layer (measured on an M4 Pro: 68 minutes for the 40 layers). Resumable: started again, it goes on after the last layer it finished.
"""

import json
import os
import shutil
import threading
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten

from . import convert_qwen4 as cq

GS = cq.GS
CLIPS = (1.0, 0.93, 0.86, 0.79, 0.72, 0.65)  # a group's range, as a share of least to largest
DAMP = 0.01  # added to H's diagonal, as a share of its mean
PRIOR = 0.1  # an expert's moment shrunk toward the layer's mean: the mean's weight, in mean experts
CHUNK = 32  # experts rounded at once
TEXTS = Path(__file__).with_name("qwen4_calibration.json")
LINEAR = ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj", "self_attn.q_proj", "self_attn.k_proj",
          "self_attn.v_proj", "self_attn.o_proj", "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj",
          "mlp.shared_expert.down_proj")
LAYER = "model.language_model.layers."


def calibrated(name: str) -> bool:
    """Is this tensor of the release one this pass rounds (the others are convert_qwen4.convert's)."""
    if not name.startswith(LAYER):
        return False
    rest = name.split(".", 4)[4]
    return rest in ("mlp.experts.gate_up_proj", "mlp.experts.down_proj") or rest in [n + ".weight" for n in LINEAR]


def bits_of(prefix: str) -> int:
    """The bits convert_qwen4 gives a calibrated tensor, by its name in the build."""
    if ".mlp.switch_mlp." in prefix:
        return 4 if prefix.endswith("down_proj") and cq.more_bits(cq.layer_of(prefix)) else 3
    return 4


def bf(x):
    return x.astype(mx.bfloat16).astype(mx.float32)


def upper_factor(H: np.ndarray, damp: float = DAMP) -> np.ndarray:
    """U upper with inverse(H + damp * mean(diag H) * I) = U^T U."""
    H = H.astype(np.float64)
    H = H + damp * max(float(np.diag(H).mean()), 1e-12) * np.eye(len(H))
    R = np.linalg.cholesky(H[::-1, ::-1])[::-1, ::-1]  # H = R R^T, R upper
    return np.linalg.inv(R).astype(np.float32)


def fit(blk, wt, bits):
    """A group's (scale, bias), each (E, R, 1): of CLIPS' ranges about the middle the one with least weighted error."""
    top = 2 ** bits - 1
    lo, hi = blk.min(-1, keepdims=True), blk.max(-1, keepdims=True)
    mid, half = (lo + hi) / 2, (hi - lo) / 2
    best = None
    for p in CLIPS:
        b = bf(mid - half * p)
        s = bf(mx.maximum(2 * half * p / top, 1e-7))
        q = mx.clip(mx.round((blk - b) / s), 0, top)
        err = (mx.square(q * s + b - blk) * wt).sum(-1, keepdims=True)
        if best is None:
            best = (err, s, b)
        else:
            take = err < best[0]
            best = (mx.where(take, err, best[0]), mx.where(take, s, best[1]), mx.where(take, b, best[2]))
    return best[1], best[2]


def gptq(W, U, bits):
    """W (E, R, C) float32 and U (E, C, C) upper with inverse(H) = U^T U -> codes (E, R, C), scales and biases
    (E, R, C / 64), and the weights they stand for (E, R, C)."""
    E, R, C = W.shape
    top = 2 ** bits - 1
    rest, codes, S, B, back = W, [], [], [], []
    for c0 in range(0, C, GS):
        c1 = c0 + GS
        blk = rest[:, :, :GS]
        Ub = U[:, c0:c1, c0:c1]
        dg = mx.diagonal(Ub, axis1=1, axis2=2)  # (E, 64)
        s, b = fit(blk, (1 / mx.square(dg))[:, None, :], bits)
        s1, b1 = s[..., 0], b[..., 0]
        qs, errs = [], []
        for j in range(GS):
            w = blk[:, :, j]
            q = mx.clip(mx.round((w - b1) / s1), 0, top)
            e = (w - (q * s1 + b1)) / dg[:, j][:, None]
            blk = blk - e[:, :, None] * Ub[:, j, :][:, None, :]
            qs.append(q)
            errs.append(e)
        Q = mx.stack(qs, -1)
        if c1 < C:
            rest = rest[:, :, GS:] - mx.stack(errs, -1) @ U[:, c0:c1, c1:]
        wq = Q * s + b
        mx.eval(Q, s, b, rest, wq)
        codes.append(Q.astype(mx.uint8)), S.append(s1), B.append(b1), back.append(wq)
    return mx.concatenate(codes, -1), mx.stack(S, -1), mx.stack(B, -1), mx.concatenate(back, -1)


def pack(q: np.ndarray, bits: int) -> np.ndarray:
    """Codes (..., n) as MLX packs them: code i in bits [i * bits, (i + 1) * bits) of little-endian uint32 words."""
    n = q.shape[-1]
    b = ((q[..., None] >> np.arange(bits, dtype=np.uint8)) & 1).astype(np.uint8).reshape(*q.shape[:-1], n * bits)
    return np.packbits(b, axis=-1, bitorder="little").view(np.uint32).reshape(*q.shape[:-1], n * bits // 32)


def plain(w, bits):
    """What convert_qwen4's build holds for ``w``: MLX's own rounding, as weights again."""
    wq, s, b = mx.quantize(w, group_size=GS, bits=bits)
    return mx.dequantize(wq, s, b, group_size=GS, bits=bits)


class Sink:
    """What a tapped layer read: its second moment, or the rows themselves (``keep``)."""

    def __init__(self, keep=False):
        self.keep, self.H, self.rows = keep, None, []

    def add(self, x):
        x = x.reshape(-1, x.shape[-1]).astype(mx.float32)
        if self.keep:
            self.rows.append(x)
        else:
            h = x.T @ x
            self.H = h if self.H is None else self.H + h

    def done(self):
        mx.eval(self.H) if self.H is not None else None
        mx.eval(*self.rows[-1:])


class Tap(nn.Module):
    def __init__(self, inner, sink):
        super().__init__()
        self.inner = inner
        self.sink = sink

    def __call__(self, x, *a, **k):
        self.sink.add(x)
        return self.inner(x, *a, **k)


class Rows:
    """The n-gram table's rows the texts read, for the model's n-gram layer (``rows(ids)`` as NgramTable's)."""

    def __init__(self, dim):
        self.dim, self.have = dim, {}

    def rows(self, ids):
        flat = np.asarray(ids).reshape(-1)
        out = np.stack([self.have[int(i)] for i in flat]) if len(flat) else np.zeros((0, self.dim), np.float32)
        return out.reshape(*np.asarray(ids).shape, self.dim)


def texts(path, tokenizer_folder):
    """The calibration texts as token ids: each question in the model's chat template (thinking off), its answer
    after it."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(tokenizer_folder), local_files_only=True, trust_remote_code=False)
    rows = []
    for t in json.loads(Path(path or TEXTS).read_text()):
        msgs = ([{"role": "system", "content": t["system"]}] if t.get("system") else []) + [{"role": "user", "content": t["prompt"]}]
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, enable_thinking=False)
        ids = ids if isinstance(ids, list) else list(ids["input_ids"])
        rows.append(ids + tok.encode(t["reply"], add_special_tokens=False))
    return rows


def round_layer(layer, i, fp, streams, inputs, log):
    """Layer ``i`` (the release's weights ``fp`` loaded) run over every text, ``streams(r)`` in and the result
    out through ``streams(r, out)``, and its calibrated tensors: {name in the layer: (codes, scales, biases)}."""
    att = layer.linear_attn if layer.is_linear else layer.self_attn
    first, last = ("in_proj_qkv", "out_proj") if layer.is_linear else ("q_proj", "o_proj")
    sinks = {"in": Sink(), "out": Sink(), "mlp": Sink(keep=True), "sdown": Sink()}
    setattr(att, first, Tap(att[first], sinks["in"]))
    setattr(att, last, Tap(att[last], sinks["out"]))
    layer.mlp.shared_expert.down_proj = Tap(layer.mlp.shared_expert.down_proj, sinks["sdown"])
    layer.mlp = Tap(layer.mlp, sinks["mlp"])
    for r in range(len(inputs)):
        o = layer(streams(r), inputs[r], None, None)
        mx.eval(o)
        for s in sinks.values():
            s.done()
        streams(r, o)
        del o
    layer.mlp = layer.mlp.inner
    layer.mlp.shared_expert.down_proj = layer.mlp.shared_expert.down_proj.inner
    setattr(att, first, att[first].inner)
    setattr(att, last, att[last].inner)
    X = mx.concatenate(sinks["mlp"].rows, 0)  # what the experts read, (N, hidden)
    mx.eval(X)
    sinks["mlp"].rows = []
    new = {}

    def put(name, H):
        """One tensor (R, C) against the moment H (C, C) of what it reads."""
        W, bits = fp[name + ".weight"], 4
        U = mx.array(upper_factor(np.array(H)))[None]
        Wf = W.astype(mx.float32)
        q, s, b, back = gptq(Wf[None], U, bits)
        new[name] = (q[0], s[0], b[0])
        dn, do = back[0] - Wf, plain(W, bits).astype(mx.float32) - Wf
        base = ((Wf @ H) * Wf).sum()
        log(f"{LAYER}{i}.{name} bits={bits} shape={tuple(W.shape)} calibrated: error on its inputs "
            f"{float(((dn @ H) * dn).sum() / base):.5f} (plain {float(((do @ H) * do).sum() / base):.5f})")

    pre = "linear_attn." if layer.is_linear else "self_attn."
    for nm in (("in_proj_qkv", "in_proj_z") if layer.is_linear else ("q_proj", "k_proj", "v_proj")):
        put(pre + nm, sinks["in"].H)
    put(pre + last, sinks["out"].H)
    Hx = X.T @ X
    put("mlp.shared_expert.gate_proj", Hx)
    put("mlp.shared_expert.up_proj", Hx)
    put("mlp.shared_expert.down_proj", sinks["sdown"].H)

    # the routed experts: who reads what, with what weight (the release's router)
    top_k = layer.mlp.top_k
    gates = mx.softmax(X @ fp["mlp.gate.weight"].astype(mx.float32).T, axis=-1, precise=True)
    inds = mx.argpartition(gates, kth=-top_k, axis=-1)[..., -top_k:]
    sc = mx.take_along_axis(gates, inds, axis=-1)
    if layer.mlp.norm_topk_prob:
        sc = sc / sc.sum(-1, keepdims=True)
    inds_n, sc_n = np.array(inds).reshape(-1), np.array(sc).reshape(-1)
    order = np.argsort(inds_n, kind="stable")
    tok_of, sc_of = (order // top_k).astype(np.int32), sc_n[order]
    E = gates.shape[-1]
    start = np.concatenate([[0], np.cumsum(np.bincount(inds_n, minlength=E))])
    wtok = mx.square(sc).sum(-1)
    Xw = X * mx.sqrt(wtok)[:, None]
    Hbar = (Xw.T @ Xw) / wtok.sum()  # the layer's mean moment, a unit of routing weight
    mbar = float(wtok.sum()) / E
    mx.eval(Hbar)
    del Xw, gates
    G, Up, D = (fp[f"mlp.switch_mlp.{n}.weight"] for n in ("gate_proj", "up_proj", "down_proj"))
    dbits = bits_of(f"{LAYER}{i}.mlp.switch_mlp.down_proj")
    mid = G.shape[1]
    keys = ("gq", "gs", "gb", "uq", "us", "ub", "dq", "ds", "db")
    acc = {k: [] for k in keys}
    stat = np.zeros(3)
    for e0 in range(0, E, CHUNK):
        es = range(e0, min(E, e0 + CHUNK))
        Xe = []
        for e in es:
            sl = slice(start[e], start[e + 1])
            Xe.append((X[mx.array(tok_of[sl])], mx.array(sc_of[sl])[:, None]) if sl.stop > sl.start
                      else (mx.zeros((1, X.shape[1])), mx.zeros((1, 1))))
        Hs = mx.stack([(x * s).T @ (x * s) for x, s in Xe]) + PRIOR * mbar * Hbar
        mx.eval(Hs)
        U = mx.array(np.stack([upper_factor(h) for h in np.array(Hs)]))
        W = mx.concatenate([G[e0:es.stop], Up[e0:es.stop]], axis=1).astype(mx.float32)
        q, s, b, back = gptq(W, U, 3)
        Wo = mx.concatenate([plain(G[e0:es.stop], 3), plain(Up[e0:es.stop], 3)], axis=1).astype(mx.float32)
        dn, do = back - W, Wo - W
        stat += [float(((do @ Hs) * do).sum()), float(((dn @ Hs) * dn).sum()), float(((W @ Hs) * W).sum())]
        del U, Hs, Wo, dn, do
        # the down projections: what the rounded gate and up projections give them
        Hd = []
        for k, (x, s_) in enumerate(Xe):
            z = x @ back[k].T
            h = nn.silu(z[:, :mid]) * z[:, mid:] * s_
            Hd.append(h.T @ h)
        Hd, Wd = mx.stack(Hd), D[e0:es.stop].astype(mx.float32)
        Hd = Hd + PRIOR * Hd.mean(0)
        mx.eval(Hd, Wd)
        Ud = mx.array(np.stack([upper_factor(h) for h in np.array(Hd)]))
        qd, sd, bd, _ = gptq(Wd, Ud, dbits)
        for key, v in zip(keys, (q[:, :mid], s[:, :mid], b[:, :mid], q[:, mid:], s[:, mid:], b[:, mid:], qd, sd, bd)):
            mx.eval(v)
            acc[key].append(v)
        del Xe, W, back, Hd, Wd, Ud, q, s, b, qd, sd, bd
        mx.clear_cache()
    cat = {k: mx.concatenate(acc.pop(k), 0) for k in keys}
    mx.eval(*cat.values())
    new["mlp.switch_mlp.gate_proj"] = (cat["gq"], cat["gs"], cat["gb"])
    new["mlp.switch_mlp.up_proj"] = (cat["uq"], cat["us"], cat["ub"])
    new["mlp.switch_mlp.down_proj"] = (cat["dq"], cat["ds"], cat["db"])
    counts = np.diff(start)
    log(f"{LAYER}{i}.mlp.switch_mlp gate_proj and up_proj bits=3, down_proj bits={dbits} calibrated: error on gate and "
        f"up's inputs {stat[1] / stat[2]:.5f} (plain {stat[0] / stat[2]:.5f}); tokens an expert: median "
        f"{int(np.median(counts))}, least {counts.min()}")
    return new


def convert_all(staging, outdir, texts_path=None):
    """convert_qwen4.convert_all with the calibrated tensors rounded here: the same build folder."""
    import locals.models as lm

    lm.register()
    from .models import qwen4_moe as q4

    staging, outdir = Path(staging), Path(outdir)
    meta, index, files, outname = cq.begin(staging, outdir)
    work = meta / "calibration"
    state_path = work / "state.json"
    done = lambda f: (meta / (outname[f] + ".done")).exists()  # noqa: E731
    if not state_path.exists() and any(done(f) and any(calibrated(k) for k, v in index.items() if v == f) for f in files):
        raise SystemExit(f"{outdir} holds a build made without --calibrate, or part of one: give --out another folder")
    (work / "tensors").mkdir(parents=True, exist_ok=True)
    mx.set_cache_limit(512 << 20)

    cfg = json.loads((meta / "config.json").read_text())
    model = q4.Model(q4.ModelArgs.from_dict(cfg))
    body = model.language_model.model
    n_layers = len(body.layers)
    rows = texts(texts_path, meta)
    tokens = sum(len(r) for r in rows)
    print(f"{len(rows)} calibration texts, {tokens} tokens", flush=True)

    def layer_names(i):
        return [k for k in index if k.startswith(f"{LAYER}{i}.") and cq.NGRAM not in k and k.split(".")[-1] not in q4.NGRAM_CONSTS]

    file_layers = {}  # a file of the release -> the last layer that reads it
    for i in range(n_layers):
        for k in layer_names(i):
            file_layers[index[k]] = i
    first_layer = 0
    if state_path.exists():
        st = json.loads(state_path.read_text())
        if (st["texts"], st["tokens"]) != (len(rows), tokens):
            raise SystemExit(f"{outdir} was started with other calibration texts")
        first_layer = st["layer"] + 1
        print(f"going on at layer {first_layer}", flush=True)
    at = [first_layer]  # the layer being made: a file a layer from here on reads is kept
    held, pending = {}, {}
    qlog = open(meta / "quant_log.txt", "a")

    def log(line):
        qlog.write(line + "\n")
        print("  " + line, flush=True)

    def get(f):
        p = staging / f
        mark = Path(str(p) + ".ok")
        if not mark.exists():
            t = time.time()
            cq.fetch(f, str(staging))
            mark.write_text("")
            size = p.stat().st_size
            print(f"downloaded {f} {size / 1e9:.2f} GB in {time.time() - t:.0f} s", flush=True)

    def useful(f):
        return not done(f) or file_layers.get(f, -1) >= at[0]

    def need(f):
        """A file of the release, open; the next one that will be read is downloaded meanwhile."""
        if f in pending:
            pending.pop(f).join()
        if f not in held:
            get(f)
            held[f] = mx.load(str(staging / f))
            nxt = next((g for g in files[files.index(f) + 1:] if useful(g) and g not in held), None)
            if nxt and nxt not in pending and not Path(str(staging / nxt) + ".ok").exists():
                pending[nxt] = threading.Thread(target=get, args=(nxt,), daemon=True)
                pending[nxt].start()
        return held[f]

    def close(f):
        """The file's part of the build, once no layer reads it: its calibrated tensors from the layers' pass,
        the rest as convert_qwen4 makes them. Then the release's file is deleted."""
        if not done(f):
            t = time.time()
            weights = need(f)
            out, quant = {}, {}
            for name in sorted(weights):
                if calibrated(name):
                    part = mx.load(str(work / "tensors" / (name + ".safetensors")))
                    out.update(part)
                    quant.update({k[: -len(".weight")]: {"group_size": GS, "bits": bits_of(k[: -len(".weight")])}
                                  for k in part if k.endswith(".weight")})
                else:
                    cq.convert(name, weights[name], out, quant, qlog, outdir)
                mx.eval(*out.values())
            qlog.flush()
            cq.save_file(outdir, meta, outname[f], out, quant)
            del weights, out
            for name in index:
                if index[name] == f and calibrated(name):
                    (work / "tensors" / (name + ".safetensors")).unlink()
            print(f"converted {f} -> {outname[f]} in {time.time() - t:.0f} s; free disk "
                  f"{shutil.disk_usage(str(outdir)).free / 1e9:.1f} GB", flush=True)
        held.pop(f, None)
        for p in (staging / f, Path(str(staging / f) + ".ok")):
            p.unlink(missing_ok=True)
        mx.clear_cache()

    def settle():
        for f in list(held):
            if file_layers.get(f, -1) < at[0]:
                close(f)

    def named(names):
        """The release's tensors as the model names them, not quantized."""
        out = {}
        for name in names:
            t = need(index[name])[name]
            if name.endswith(".mlp.experts.gate_up_proj"):
                base = name[: -len("experts.gate_up_proj")] + "switch_mlp."
                mid = t.shape[-2] // 2
                out[base + "gate_proj.weight"], out[base + "up_proj.weight"] = t[..., :mid, :], t[..., mid:, :]
            elif name.endswith(".mlp.experts.down_proj"):
                out[name[: -len("experts.down_proj")] + "switch_mlp.down_proj.weight"] = t
            elif name.endswith("conv1d.weight"):
                out[name] = t.moveaxis(2, 1) if t.shape[-1] != 1 else t
            else:
                out[name] = t
        return out

    # the embedding and the n-gram layer's constants; the table's rows the texts read
    consts = [k for k in index if k.split(".")[-1] in q4.NGRAM_CONSTS]
    w = model.sanitize(named(["model.language_model.embed_tokens.weight"] + consts))
    model.load_weights([(k, v) for k, v in w.items() if ".layers." not in k], strict=False)
    mx.eval(body.embed_tokens.parameters())
    ple = next(l.ple for l in body.layers if "ple" in l)
    ple.consts = getattr(model, "_ngram_consts", None)
    want = sorted({int(i) for r in rows for i in np.asarray(ple.ids(np.array([r]), None)).reshape(-1)})
    table, cache = Rows(cq.NGRAM_DIM), work / "rows.npz"
    if cache.exists():
        z = np.load(cache)
        table.have = dict(zip(z["ids"].tolist(), z["rows"]))
    missing = [i for i in want if i not in table.have]
    by_part = {}
    for i in missing:
        by_part.setdefault(i // cq.NGRAM_ROWS, []).append(i)
    name_of = {int(k.split(cq.NGRAM)[1].split(".")[0]): k for k in index if cq.NGRAM in k}
    for f in files:
        mine = sorted(p for p in by_part if index[name_of[p]] == f)
        if not mine and (done(f) or not any(index[k] == f for k in name_of.values())):
            continue
        for p in mine:
            t = need(f)[name_of[p]]
            got = np.array(t[mx.array(np.array(by_part[p]) - p * cq.NGRAM_ROWS)].astype(mx.float32))
            table.have.update(zip(by_part[p], got))
        need(f)
        settle()
    if missing:
        np.savez(cache, ids=np.array(want), rows=np.stack([table.have[i] for i in want]))
    ple.table = table
    print(f"{len(want)} rows of the n-gram table", flush=True)

    # every text's streams wait on the disk (32 KB a token), in two folders in turn: a layer reads one and writes
    # the other, and state.json names the layer whose output is whole
    inputs = [mx.array([r]) for r in rows]
    sdirs = [work / "streams" / d for d in "ab"]
    for d in sdirs:
        d.mkdir(parents=True, exist_ok=True)
    if first_layer == 0:
        for r, x in enumerate(inputs):
            h = body.embed_tokens(x).astype(mx.float32)
            np.save(sdirs[0] / f"{r}.npy", np.array(mx.concatenate([h] * body.args.hc_count, axis=-1)))

    t0 = time.time()
    for i in range(first_layer, n_layers):
        layer, tl = body.layers[i], time.time()
        at[0] = i
        w = model.sanitize(named(layer_names(i)))
        prefix = f"language_model.model.layers.{i}."
        fp = {k[len(prefix):]: v for k, v in w.items() if k.startswith(prefix)}
        layer.load_weights(list(fp.items()), strict=False)

        def streams(r, out=None, src=sdirs[i % 2], dst=sdirs[(i + 1) % 2]):
            if out is None:
                return mx.array(np.load(src / f"{r}.npy"))
            np.save(dst / f"{r}.npy", np.array(out))

        new = round_layer(layer, i, fp, streams, inputs, log)
        qlog.flush()
        for name in layer_names(i):  # the layer's calibrated tensors, by the release's tensor they come from
            if not calibrated(name):
                continue
            rest = name[len(f"{LAYER}{i}."):]
            mine = {"mlp.experts.gate_up_proj": ("mlp.switch_mlp.gate_proj", "mlp.switch_mlp.up_proj"),
                    "mlp.experts.down_proj": ("mlp.switch_mlp.down_proj",)}.get(rest, (rest[: -len(".weight")],))
            out = {}
            for nm in mine:
                q, s, b = new.pop(nm)
                base = f"{LAYER}{i}.{nm}"
                out[base + ".weight"] = mx.array(pack(np.array(q), bits_of(base)))
                out[base + ".scales"], out[base + ".biases"] = s.astype(mx.bfloat16), b.astype(mx.bfloat16)
            mx.save_safetensors(str(work / "tensors" / (name + ".safetensors")), out)
            del out
        assert not new, list(new)
        state_path.write_text(json.dumps({"layer": i, "texts": len(rows), "tokens": tokens}))
        layer.update(tree_unflatten([(k, mx.zeros((1,))) for k, _ in tree_flatten(layer.parameters())]))
        del fp, w
        at[0] = i + 1
        for f in list(held):  # (opened again: the tensors this layer read are held in memory by the old dictionary)
            held[f] = mx.load(str(staging / f))
        settle()
        mx.clear_cache()
        print(f"layer {i}: {time.time() - tl:.0f} s ({time.time() - t0:.0f} in all), peak memory "
              f"{mx.get_peak_memory() / 1e9:.1f} GB", flush=True)
        mx.reset_peak_memory()

    for f in files:
        if not done(f) or f in held:
            close(f)
    qlog.close()
    shutil.rmtree(work)
    cq.finish(outdir, meta, files, outname, calibration={
        "method": "gptq", "texts": len(rows), "tokens": tokens, "damp": DAMP, "expert_prior": PRIOR, "ranges": list(CLIPS)})
