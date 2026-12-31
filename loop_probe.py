#!/usr/bin/env python3
"""CTC probe: does a *trained* loop on one encoder stack help TinyASR?

Recipe (DCA 2612.39586 + LARM 2606.04678): freeze the pretrained Zipformer2 (v9a)
encoder, attach LoRA to a copy of the stack, loop it a second time through an
InputGate (x0 + g*(x1-x0)), FiLM on pass 2, anchored blend of pass 1/2 outputs
with a temporal-difference term, CTC head with 1/4 : 3/4 loss weights and a
stop-grad penalty when pass 2 is worse than pass 1.
"""
import argparse, contextlib, json, math, os, random, sys, time, types, unicodedata, warnings
warnings.filterwarnings("ignore")
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def _shims():
    ef = types.ModuleType("icefall"); sys.modules.setdefault("icefall", ef)
    eu = types.ModuleType("icefall.utils"); sys.modules["icefall.utils"] = eu

    @contextlib.contextmanager
    def torch_autocast(enabled=True, device="cuda", dtype=None):
        if enabled and torch.cuda.is_available():
            with torch.autocast(device_type="cuda", dtype=dtype or torch.float16):
                yield
        else:
            yield

    eu.torch_autocast = torch_autocast
    k2 = types.ModuleType("k2"); sys.modules["k2"] = k2
    k2.swoosh_l_forward = lambda x: torch.logaddexp(torch.zeros_like(x), x - 4.0) - 0.08 * x - 0.035
    k2.swoosh_l = k2.swoosh_l_forward
    k2.swoosh_r_forward = lambda x: torch.logaddexp(torch.zeros_like(x), x - 1.0) - 0.08 * x - 0.313261687
    k2.swoosh_r = k2.swoosh_r_forward


_shims()
from zipformer import Zipformer2
from scaling import convert_num_channels
from subsampling import Conv2dSubsampling
from safetensors.torch import load_file
import scaling as _scaling


def _swoosh_r_fwd(x):
    # stable log(1+exp(x-1)) - 0.08x - 0.31326: the original exp/log form overflows for x-1 > 88
    # and its `where(inf -> x)` mask then yields 0*inf = nan in backward (torch ExpBackward0).
    return torch.nn.functional.softplus(x - 1.0) - 0.08 * x - 0.313261687


def _swoosh_l_fwd(x):
    return torch.nn.functional.softplus(x - 4.0) - 0.08 * x - 0.035


_scaling.SwooshRForward = _swoosh_r_fwd
_scaling.SwooshLForward = _swoosh_l_fwd


# ------------------------------------------------------------------ text / vocab
def norm_text(s: str) -> str:
    s = s.lower().replace("\u2019", "'")
    out = []
    for ch in s:
        if ch.isalnum():
            out.append(ch)
        else:
            out.append(" ")
    return " ".join("".join(out).split())


class Vocab:
    def __init__(self, chars):
        self.blank = 0
        self.itos = ["<blank>"] + list(chars)
        self.stoi = {c: i + 1 for i, c in enumerate(chars)}

    def encode(self, text):
        return [self.stoi[c] for c in norm_text(text) if c in self.stoi]

    def decode_greedy(self, ids):
        """ids: list of ints (frame argmax, blank=0)."""
        out, prev = [], -1
        for k in ids:
            if k != prev and k != 0:
                out.append(self.itos[k])
            prev = k
        return "".join(out)


# ------------------------------------------------------------------ features
def fbank(wav: np.ndarray, sr: int = 16000) -> torch.Tensor:
    import torchaudio
    x = torch.from_numpy(np.asarray(wav, dtype=np.float32)).unsqueeze(0)
    return torchaudio.compliance.kaldi.fbank(
        x, num_mel_bins=80, frame_length=25.0, frame_shift=10.0, dither=0.0,
        energy_floor=1e-10, preemphasis_coefficient=0.97, raw_energy=True,
        low_freq=20.0, high_freq=-400.0, remove_dc_offset=True,
        round_to_power_of_two=True, window_type="povey", use_energy=False,
        vtln_low=100.0, vtln_high=-500.0, vtln_warp=1.0,
        sample_frequency=float(sr), snip_edges=False,
    )


# ------------------------------------------------------------------ LoRA
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=8, alpha=16.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        inf, outf = base.in_features, base.out_features
        self.A = nn.Parameter(torch.zeros(r, inf))
        self.B = nn.Parameter(torch.zeros(outf, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = alpha / r

    def forward(self, x):
        y = self.base(x)
        dt = x.dtype
        return y + ((x @ self.A.to(dt).t()) @ self.B.to(dt).t()) * self.scale


def attach_lora(module: nn.Module, r=8, alpha=16.0):
    for name, child in list(module.named_children()):
        if isinstance(child, LoRALinear):
            continue
        if isinstance(child, nn.Linear):
            setattr(module, name, LoRALinear(child, r, alpha))
        else:
            attach_lora(child, r, alpha)


class LoopCfg(nn.Module):
    def __init__(self, dim: int, mod2: nn.Module, stack: int):
        super().__init__()
        self.stack = stack
        self.mod2 = mod2
        self.gate = nn.Parameter(torch.zeros(dim))
        self.gamma = nn.Parameter(torch.ones(dim))
        self.beta = nn.Parameter(torch.zeros(dim))
        self.lam = nn.Parameter(torch.zeros(()))
        self.eta = nn.Parameter(torch.zeros(()))


def build(stack=3, r=8, lora=True, device="cpu"):
    cfg = json.load(open(os.path.join(HERE, "config.json")))
    rc = cfg["runtime_config"]
    n = rc["n_stacks"]
    g = lambda k: tuple(rc[f"{k}.{i}"] for i in range(n))
    enc = Zipformer2(
        output_downsampling_factor=2, downsampling_factor=g("downsampling_factor"),
        encoder_dim=g("encoder_dim"), num_encoder_layers=g("num_encoder_layers"),
        encoder_unmasked_dim=g("encoder_dim"), query_head_dim=g("query_head_dim"),
        pos_head_dim=g("pos_head_dim"), value_head_dim=g("value_head_dim"),
        pos_dim=rc["pos_dim"], num_heads=g("num_heads"), feedforward_dim=g("feedforward_dim"),
        cnn_module_kernel=g("cnn_module_kernel"), dropout=0.0, warmup_batches=4000.0,
        causal=True, chunk_size=(-1,), left_context_frames=(-1,),
    )
    emb = Conv2dSubsampling(in_channels=80, out_channels=g("encoder_dim")[0], dropout=0.0)
    sd = load_file(os.path.join(HERE, "model.safetensors"))
    r1 = emb.load_state_dict({k[len("encoder_embed."):]: v for k, v in sd.items()
                              if k.startswith("encoder_embed.")}, strict=False)
    r2 = enc.load_state_dict({k[len("encoder."):]: v for k, v in sd.items()
                              if k.startswith("encoder.")}, strict=False)
    print("embed  missing:", r1.missing_keys, "unexpected:", r1.unexpected_keys)
    print("encoder missing:", len(r2.missing_keys), r2.missing_keys[:4],
          "unexpected:", len(r2.unexpected_keys), r2.unexpected_keys[:4])
    lang = nn.Embedding(16, g("encoder_dim")[0])
    lang.load_state_dict({"weight": sd["lang_embed.weight"]})
    for p in list(enc.parameters()) + list(emb.parameters()) + list(lang.parameters()):
        p.requires_grad_(False)
    import copy
    mod2 = copy.deepcopy(enc.encoders[stack])
    for p in mod2.parameters():
        p.requires_grad_(False)
    if lora:
        attach_lora(mod2, r=r)
    loop = LoopCfg(enc.encoder_dim[stack], mod2, stack)
    head = nn.Linear(max(g("encoder_dim")), 512)  # placeholder, replaced by vocab size later
    return emb, enc, lang, loop, head


def encode(emb, lang, enc, feats, lens, lang_idx, loop=None, use_loop=True):
    """feats (N,T,80), lens (N,) fbank frames -> (N,T',512), lens_out (N,)"""
    x, x_lens = emb(feats, lens)                       # (N,T1,C), (N,)
    x = x + lang(lang_idx).unsqueeze(1).to(x.dtype)   # (N,T1,C)
    T = x.shape[1]
    pad_mask = torch.arange(T, device=x.device)[None, :] >= x_lens[:, None]  # True=pad
    x = x.permute(1, 0, 2)                            # (T,N,C)
    outs = []
    for i, module in enumerate(enc.encoders):
        ds = enc.downsampling_factor[i]
        x = convert_num_channels(x, enc.encoder_dim[i])
        kw = dict(chunk_size=-1, feature_mask=1.0, attn_mask=None,
                  src_key_padding_mask=pad_mask[..., ::ds])
        if use_loop and loop is not None and i == loop.stack:
            x0 = x
            x1 = module(x0, **kw)
            dt = x0.dtype
            x2in = x0 + loop.gate.to(dt) * (x1 - x0)
            x2 = loop.mod2(x2in, **kw)
            x2 = loop.gamma.to(dt) * x2 + loop.beta.to(dt)
            lam = torch.sigmoid(loop.lam)
            B = (1 - lam) * x1 + lam * x2
            d1 = torch.diff(x1, dim=0, prepend=x1[:1])
            d2 = torch.diff(x2, dim=0, prepend=x2[:1])
            x = B + loop.eta.to(dt) * (d1 - d2)
        else:
            x = module(x, **kw)
        outs.append(x)
    x = enc._get_full_dim_output(outs)
    x = enc.downsample_output(x)
    out_lens = (x_lens + 1) // 2
    return x.permute(1, 0, 2), out_lens


def ctc_loss(logits, out_lens, targets, tgt_lens):
    # logits (N,T,V) raw; torch ctc wants log_probs, (T,N,V)
    logp = F.log_softmax(logits.float(), dim=-1).permute(1, 0, 2)
    return F.ctc_loss(logp, targets, out_lens.clamp(min=1), tgt_lens, blank=0, zero_infinity=True)


def greedy(logits, out_lens, vocab):
    ids = logits.argmax(-1).cpu().tolist()
    return [vocab.decode_greedy(row[:int(l)]) for row, l in zip(ids, out_lens)]


def _ed(a, b):
    dp = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev = dp[0]; dp[0] = i
        for j, y in enumerate(b, 1):
            cur = dp[j]; dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (x != y)); prev = cur
    return dp[-1]


def wer(refs, hyps):
    e = n = 0
    for r, h in zip(refs, hyps):
        r = norm_text(r).split(); h = norm_text(h).split()
        e += _ed(r, h); n += len(r)
    return 100.0 * e / max(n, 1)


def cer(refs, hyps):
    e = n = 0
    for r, h in zip(refs, hyps):
        r = norm_text(r); h = norm_text(h)
        e += _ed(r, h); n += len(r)
    return 100.0 * e / max(n, 1)


def collate(batch, vocab):
    feats = [f if isinstance(f, torch.Tensor) else fbank(f) for f, _ in batch]
    feats = [f.float().clone() for f in feats]
    lens = torch.tensor([f.shape[0] for f in feats], dtype=torch.long)
    T = int(lens.max())
    X = torch.zeros(len(feats), T, 80)
    for i, f in enumerate(feats):
        X[i, :f.shape[0]] = f
    tg = [torch.tensor(vocab.encode(t), dtype=torch.long) for _, t in batch]
    tgt_lens = torch.tensor([len(t) for t in tg], dtype=torch.long)
    U = int(max(tgt_lens.max().item(), 1))
    Y = torch.zeros(len(tg), U, dtype=torch.long)
    for i, t in enumerate(tg):
        Y[i, :len(t)] = t
    return X, lens, Y, tgt_lens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="en_us")
    ap.add_argument("--lang-id", type=int, default=0)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--bs", type=int, default=1)
    ap.add_argument("--ntrain", type=int, default=1200)
    ap.add_argument("--ntest", type=int, default=80)
    ap.add_argument("--stack", type=int, default=3)
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="tiny random tensors, no data")
    ap.add_argument("--anomaly", action="store_true")
    ap.add_argument("--hooks", action="store_true")
    args = ap.parse_args()
    torch.manual_seed(0); random.seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", dev, "cuda:", torch.cuda.is_available(), flush=True)

    if args.smoke:
        emb, enc, lang, loop, head = build(stack=args.stack, r=args.lora_r, device=dev)
        emb, enc, lang, loop = emb.to(dev), enc.to(dev), lang.to(dev), loop.to(dev)
        enc.eval(); emb.eval()
        X = torch.randn(2, 400, 80, device=dev)
        lens = torch.tensor([400, 300], device=dev)
        li = torch.tensor([args.lang_id, args.lang_id], device=dev)
        with torch.no_grad():
            o1, l1 = encode(emb, lang, enc, X, lens, li, loop, use_loop=False)
            o2, l2 = encode(emb, lang, enc, X, lens, li, loop, use_loop=True)
        print("shapes", o1.shape, l1, o2.shape, l2)
        V = 32
        h = nn.Linear(512, V).to(dev)
        logits = h(o2)
        Y = torch.randint(1, V, (2, 6), device=dev); Yl = torch.tensor([6, 4], device=dev)
        loss = ctc_loss(logits, l2, Y, Yl)
        loss.backward()
        gs = [n for n, p in loop.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0]
        print("loss", float(loss), "params with grad:", len(gs), gs[:6])
        print("SMOKE OK")
        return

    from datasets import load_dataset
    print("loading fleurs", args.lang, flush=True)
    ds = load_dataset("google/fleurs", args.lang, split="train", trust_remote_code=True)
    n = min(args.ntrain, len(ds))
    rng = random.Random(0)
    idxs = list(range(len(ds))) if len(ds) <= n else rng.sample(range(len(ds)), n)
    train = [(np.asarray(ds[i]["audio"]["array"], dtype=np.float32),
              ds[i].get("raw_transcription") or ds[i]["transcription"]) for i in idxs]
    te = load_dataset("google/fleurs", args.lang, split="test", trust_remote_code=True)
    nt = min(args.ntest, len(te))
    test = [(np.asarray(te[i]["audio"]["array"], dtype=np.float32),
             te[i].get("raw_transcription") or te[i]["transcription"]) for i in range(nt)]
    print("train", len(train), "test", len(test), flush=True)
    t0f = time.time()
    train = [(fbank(w), t) for w, t in train]
    test = [(fbank(w), t) for w, t in test]
    print(f"fbank cached in {time.time()-t0f:.0f}s", flush=True)

    uniq = sorted(set("".join(norm_text(t) for _, t in train)))
    vocab = Vocab(uniq)
    V = len(vocab.itos)
    print("vocab size", V, "".join(vocab.itos[1:])[:80], flush=True)

    emb, enc, lang, loop, _ = build(stack=args.stack, r=args.lora_r, device=dev)
    head = nn.Linear(512, V)
    emb, enc, lang, loop, head = emb.to(dev), enc.to(dev), lang.to(dev), loop.to(dev), head.to(dev)
    emb.eval(); enc.eval(); loop.eval(); head.train()
    trainable = [p for p in list(loop.parameters()) + list(head.parameters()) if p.requires_grad]
    print("trainable params:", sum(p.numel() for p in trainable), flush=True)
    nan_hits = []

    def _mk(name):
        def _h(mod, gi, go):
            if gi and gi[0] is not None and not torch.isfinite(gi[0]).all():
                nan_hits.append(name)
        return _h

    if args.hooks:
        for nm, md in loop.mod2.named_modules():
            if nm:
                md.register_full_backward_hook(_mk('mod2.' + nm))
        for i in (4, 5):
            for nm, md in enc.encoders[i].named_modules():
                if nm:
                    md.register_full_backward_hook(_mk(f'stk{i}.' + nm))
        head.register_full_backward_hook(_mk('head'))
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    use_amp = bool(args.fp16 and dev == "cuda")
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    except Exception:
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    li_val = torch.tensor([args.lang_id], device=dev)

    @torch.no_grad()
    def evaluate(tag):
        refs = [t for _, t in test]
        print(f"[{tag}] ref0  {norm_text(refs[0])[:70]!r}", flush=True)
        for mode in ("pass1", "loop"):
            hyps, losses = [], []
            for s in range(0, len(test), 8):
                batch = test[s:s + 8]
                X, lens, Y, Yl = collate(batch, vocab)
                X, lens, Y, Yl = X.to(dev), lens.to(dev), Y.to(dev), Yl.to(dev)
                o, ol = encode(emb, lang, enc, X, lens, li_val.expand(len(batch)), loop, use_loop=(mode == "loop"))
                logits = head(o)
                losses.append(float(ctc_loss(logits, ol, Y, Yl)))
                hyps.extend(greedy(logits, ol, vocab))
            print(f"[{tag}] {mode:5s} wer={wer(refs, hyps):6.2f} cer={cer(refs, hyps):6.2f} ctc_loss={np.mean(losses):.3f} sample={hyps[0][:70]!r}", flush=True)

    evaluate("init")
    if args.anomaly:
        torch.autograd.set_detect_anomaly(True)
    step = 0
    t0 = time.time()
    while step < args.steps:
        idx = rng.sample(range(len(train)), args.bs)
        batch = [train[i] for i in idx]
        X, lens, Y, Yl = collate(batch, vocab)
        X, lens, Y, Yl = X.to(dev), lens.to(dev), Y.to(dev), Yl.to(dev)
        li = torch.full((len(batch),), args.lang_id, dtype=torch.long, device=dev)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            with torch.no_grad():
                o1, l1 = encode(emb, lang, enc, X, lens, li, loop, use_loop=False)
            l1_ = ctc_loss(head(o1), l1, Y, Yl)                   # head only
            o2, l2 = encode(emb, lang, enc, X, lens, li, loop, use_loop=True)
            l2_ = ctc_loss(head(o2), l2, Y, Yl)
            loss = 0.25 * l1_ + 0.75 * l2_ + 0.5 * F.relu(l2_ - l1_.detach())
        try:
            scaler.scale(loss).backward()
        except RuntimeError as e:
            import traceback as _tb
            print("BACKWARD FAILED at step", step, ":", str(e)[:2000], flush=True)
            _tb.print_exc()
            break
        scaler.unscale_(opt)
        bad = []
        for n_, p_ in list(loop.named_parameters()) + [("head." + n_, p_) for n_, p_ in head.named_parameters()]:
            if p_.grad is not None and not torch.isfinite(p_.grad).all():
                bad.append((n_, float(p_.grad.abs().max())))
        if bad:
            print(f"step {step} NONFINITE grads ({len(bad)}): {[b[0] for b in bad[:12]]} loss={float(loss):.3f} "
                  f"p1={float(l1_):.3f} p2={float(l2_):.3f}", flush=True)
            print("NAN HITS (backward order):", nan_hits[:14], flush=True)
            break
        gn = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        scaler.step(opt); scaler.update()
        step += 1
        if step % 10 == 0:
            print(f"step {step} loss {float(loss):.3f} (p1 {float(l1_):.3f} p2 {float(l2_):.3f}) "
                  f"gn {float(gn):.2f} |gate| {float(loop.gate.abs().max()):.4f} lam {float(loop.lam):.3f} "
                  f"eta {float(loop.eta):.3f} |hw| {float(head.weight.abs().max()):.3f} {time.time()-t0:.0f}s", flush=True)
        if step % args.eval_every == 0:
            evaluate(f"step{step}")
    evaluate("final")
    torch.save({"loop": loop.state_dict(), "head": head.state_dict(), "vocab": vocab.itos},
               "/content/probe/loop_ckpt.pt")
    print("saved /content/probe/loop_ckpt.pt", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
