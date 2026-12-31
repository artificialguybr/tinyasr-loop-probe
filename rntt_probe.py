"""RNN-T probe: trains the loop against the original joiner/decoder (RNN-T loss) and measures greedy WER."""
import argparse, json, os, random, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import torch
import torch.nn.functional as F
import torchaudio.functional as AF
import sentencepiece as spm
from safetensors.torch import load_file
import loop_probe as lp
from decoder import Decoder
from joiner import Joiner

HERE = os.path.dirname(os.path.abspath(__file__)) or "."
SHARED, SIZE = 32, 1024
VEN = SHARED + SIZE  # ids of language 0 (en): 0..1055


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stack", type=int, default=4)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--ntrain", type=int, default=2400)
    ap.add_argument("--ntest", type=int, default=80)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--init", default="")
    ap.add_argument("--head", action="store_true", help="unfreeze joiner+decoder while training")
    ap.add_argument("--lr-head", type=float, default=5e-5)
    ap.add_argument("--head-lora", action="store_true", help="LoRA r=8 on the joiner instead of full fine-tune")
    ap.add_argument("--solo-head", action="store_true", help="diagnostic: head (LoRA) only, loss on pass1")
    ap.add_argument("--specaug", action="store_true", help="light SpecAugment (LARM style)")
    ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument("--min-lr-ratio", type=float, default=0.03)
    ap.add_argument("--margin", type=float, default=0.5)
    ap.add_argument("--langs", default="en_us", help="comma-separated FLEURS configs, e.g. en_us,es_419,it_it,pt_br")
    ap.add_argument("--own-loss", action="store_true", help="own vectorised DP RNN-T loss instead of torchaudio")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    torch.manual_seed(0); random.seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", dev, flush=True)

    emb, enc, lang, loop, _ = lp.build(stack=args.stack, r=8, device=dev)
    sd = load_file(os.path.join(HERE, "model.safetensors"))
    dec = Decoder(vocab_size=4128, decoder_dim=512, blank_id=0, context_size=2)
    r = dec.load_state_dict({k.split(".", 1)[1]: v for k, v in sd.items() if k.startswith("decoder.")})
    print("dec", r.missing_keys[:3], r.unexpected_keys[:3], flush=True)
    joi = Joiner(encoder_dim=512, decoder_dim=512, joiner_dim=512, vocab_size=4128, num_durations=0)
    r = joi.load_state_dict({k.split(".", 1)[1]: v for k, v in sd.items() if k.startswith("joiner.")})
    print("joi", r.missing_keys[:3], r.unexpected_keys[:3], flush=True)
    if args.init and os.path.exists(args.init):
        ck = torch.load(args.init, map_location="cpu")
        loop.load_state_dict(ck["loop"])
        print("warm start from", args.init, flush=True)
    for m in (emb, enc, lang, dec, joi):
        for p in m.parameters():
            p.requires_grad_(False)
    if args.head:
        for p in list(dec.parameters()) + list(joi.parameters()):
            p.requires_grad_(True)
    if args.head_lora:
        for nm in ("encoder_proj", "decoder_proj", "output_linear"):
            setattr(joi, nm, lp.LoRALinear(getattr(joi, nm), r=8).to(dev))
    emb, enc, lang, loop = emb.to(dev), enc.to(dev), lang.to(dev), loop.to(dev)
    dec, joi = dec.to(dev), joi.to(dev)
    emb.eval(); enc.eval(); lang.eval(); dec.eval(); joi.eval(); loop.eval()
    trainable = [p for p in list(loop.parameters()) + list(dec.parameters()) + list(joi.parameters()) if p.requires_grad]
    print("trainable:", sum(p.numel() for p in trainable), flush=True)

    LANG_IDS = {"en_us": 0, "es_419": 1, "it_it": 2, "pt_br": 3}
    LANG_CODES = {0: "en", 1: "es", 2: "it", 3: "pt"}
    used_langs = [LANG_IDS[x.strip()] for x in args.langs.split(",") if x.strip()]
    sps = {k: spm.SentencePieceProcessor(model_file=os.path.join(HERE, f"tok_{LANG_CODES[k]}.model"))
           for k in used_langs}

    def toks(text, k=0):
        return [SHARED + i for i in sps[k].encode(text)]

    def rows_for(k):
        if k == 0:
            return torch.arange(0, SHARED + SIZE, device=dev)
        return torch.cat([torch.arange(0, SHARED, device=dev),
                          torch.arange(SHARED + k * SIZE, SHARED + (k + 1) * SIZE, device=dev)])

    ROWS = {k: rows_for(k) for k in (0, 1, 2, 3)}

    def encode1(X, lens, li, use_loop):
        return lp.encode(emb, lang, enc, X, lens, li, loop, use_loop=use_loop)

    def out_linear_ven(h, k=0):
        r = ROWS[k]
        ol = joi.output_linear
        if hasattr(ol, "A"):
            dt = h.dtype
            base = F.linear(h, ol.base.weight[r], ol.base.bias[r])
            return base + ((h @ ol.A.to(dt).t()) @ ol.B[r].to(dt).t()) * ol.scale
        return F.linear(h, ol.weight[r], ol.bias[r])

    def logits_for(o, y, k=0):
        # o (T,C); y list[int] -> (T, U+1, VEN)
        U = len(y)
        full = [0, 0] + y
        win = torch.tensor([[full[u], full[u + 1]] for u in range(U + 1)], device=dev)
        dout = dec(win, need_pad=False).squeeze(1)          # (U+1, 512)
        e = joi.encoder_proj(o)                             # (T, 512)
        d = joi.decoder_proj(dout)                           # (U+1, 512)
        h = torch.tanh(e[:, None, :] + d[None, :, :])       # (T, U+1, 512)
        return out_linear_ven(h, k)

    def rnnt_loss_own(logits, logit_lens, targets, target_lens):
        # Vectorised RNN-T loss (standard DP): blank from (t-1,u), label from (t,u-1) with row min(t,T-1).
        B, T, U1, V = logits.shape
        lse = torch.logsumexp(logits, dim=-1)                  # (B,T,U1)
        logp_b = logits[..., 0] - lse                           # (B,T,U1)
        U = U1 - 1
        yexp = targets.long()[:, None, :].expand(B, T, U)
        lbl = (logits[:, :, :-1, :].gather(-1, yexp.unsqueeze(-1)).squeeze(-1)
               - lse[:, :, :-1])                                 # (B,T,U)
        lbl = torch.cat([lbl, lbl[:, T - 1:T, :]], dim=1)       # (B,T+1,U)
        # u = 0: blanks only
        P0 = torch.zeros(B, T + 1, device=logits.device)
        P0[:, 1:] = torch.cumsum(logp_b[:, :, 0], dim=1)
        prev = P0
        for u in range(1, U1):
            d = prev + lbl[:, :, u - 1]
            P = torch.zeros(B, T + 1, device=logits.device)
            P[:, 1:] = torch.cumsum(logp_b[:, :, u], dim=1)
            prev = P + torch.logcumsumexp(d - P, dim=1)
        out = prev[torch.arange(B, device=logits.device), target_lens.long()]
        return -out.mean()

    def rnnt_batch(items, use_loop):
        # items: list of (feats, y, lang)
        Xs, lens = [], []
        for f, _, _ in items:
            Xs.append(f); lens.append(f.shape[0])
        Tm = max(lens)
        X = torch.zeros(len(items), Tm, 80, device=dev)
        for i, f in enumerate(Xs):
            X[i, :f.shape[0]] = f.to(dev)
        l = torch.tensor(lens, device=dev)
        ks = [k for _, _, k in items]
        li = torch.tensor(ks, dtype=torch.long, device=dev)
        o, ol = encode1(X, l, li, use_loop)
        ys = [y for _, y, _ in items]
        Um = max(len(y) for y in ys)
        Tmax = int(ol.max())
        logits = torch.zeros(len(items), Tmax, Um + 1, VEN, device=dev)
        for i in range(len(items)):
            lg = logits_for(o[i, :int(ol[i])], ys[i], ks[i])
            logits[i, :lg.shape[0], :lg.shape[1]] = lg
        tgt = torch.zeros(len(items), Um, dtype=torch.int32, device=dev)
        for i, y in enumerate(ys):
            tgt[i, :len(y)] = torch.tensor(y, dtype=torch.int32)
        tl = torch.tensor([len(y) for y in ys], dtype=torch.int32, device=dev)
        if args.own_loss:
            return rnnt_loss_own(logits, ol, tgt, tl)
        loss = AF.rnnt_loss(logits.float(), tgt, ol.int(), tl, blank=0, clamp=-1,
                            reduction="mean", fused_log_softmax=True)
        return loss

    # greedy decode (same as tdt_eval.py)

    @torch.no_grad()
    def decode(enc_out, k=0):
        ctx = [0, 0]
        out_dec = dec(torch.tensor([ctx], device=dev), need_pad=False)[0, 0]
        ep = joi.encoder_proj(enc_out)
        toks = []
        for t in range(enc_out.shape[0]):
            e = ep[t]
            for _ in range(10):
                h = torch.tanh(e + joi.decoder_proj(out_dec))
                lg = out_linear_ven(h, k)
                i = int(ROWS[k][int(lg.argmax())])
                if i == 0:
                    break
                toks.append(i)
                ctx = ctx[1:] + [i]
                out_dec = dec(torch.tensor([ctx], device=dev), need_pad=False)[0, 0]
        return toks

    pieces = json.load(open(os.path.join(HERE, "tokens.json")))

    def detok(ids):
        s = "".join(pieces[i] for i in ids if i < len(pieces))
        return s.replace("▁", " ").strip()

    from datasets import load_dataset
    names = {"en_us": "en_us", "es_419": "es_419", "it_it": "it_it", "pt_br": "pt_br"}
    per = max(1, args.ntrain // max(1, len(used_langs)))
    train = []
    for k in used_langs:
        cfg = [nm for nm, i in LANG_IDS.items() if i == k][0]
        print("loading fleurs", cfg, flush=True)
        ds = load_dataset("google/fleurs", cfg, split="train", trust_remote_code=True)
        n = min(per, len(ds))
        idxs = list(range(len(ds))) if len(ds) <= n else random.Random(0).sample(range(len(ds)), n)
        for i in idxs:
            w = np.asarray(ds[i]["audio"]["array"], dtype=np.float32)
            t = ds[i].get("raw_transcription") or ds[i]["transcription"]
            y = toks(t, k)
            if y:
                train.append((lp.fbank(w).float(), y, k))
    print("train", len(train), flush=True)
    te = load_dataset("google/fleurs", "en_us", split="test", trust_remote_code=True)
    test = []
    for i in range(args.ntest):
        w = np.asarray(te[i]["audio"]["array"], dtype=np.float32)
        t = te[i].get("raw_transcription") or te[i]["transcription"]
        test.append((lp.fbank(w).float(), t, 0))

    def specaug(f):
        T = f.shape[0]
        fill = float(f.mean())
        f = f.clone()
        if random.random() < 0.9:
            w = random.randint(0, 15)
            if w > 0:
                f0 = random.randint(0, 80 - w)
                f[:, f0:f0 + w] = fill
        for _ in range(2):
            w = random.randint(0, max(1, int(0.02 * T)))
            if w > 0:
                t0 = random.randint(0, max(0, T - w))
                f[t0:t0 + w, :] = fill
        return f

    @torch.no_grad()
    def evaluate(tag, modes=("loop",)):
        refs = [t for _, t, _ in test]
        for mode in modes:
            hyps = []
            for f, t, k in test:
                X = f.unsqueeze(0).to(dev)
                l = torch.tensor([f.shape[0]], device=dev)
                li = torch.tensor([k], dtype=torch.long, device=dev)
                o, ol = encode1(X, l, li, mode == "loop")
                hyps.append(detok(decode(o[0, :int(ol[0])], k)))
            print(f"[{tag}] {mode:5s} wer={lp.wer(refs, hyps):6.2f} cer={lp.cer(refs, hyps):6.2f} "
                  f"sample={lp.norm_text(hyps[0])[:70]!r}", flush=True)
        print(f"[{tag}] ref0 {lp.norm_text(refs[0])[:70]!r}", flush=True)

    if args.smoke:
        items = train[:2]
        l2 = rnnt_batch(items, True)
        l2.backward()
        gs = [n for n, p in loop.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0]
        print("smoke loss", float(l2), "grads:", len(gs), gs[:5], flush=True)
        return

    if args.head:
        head_p = [p for p in list(dec.parameters()) + list(joi.parameters()) if p.requires_grad]
        loop_p = [p for p in loop.parameters() if p.requires_grad]
        opt = torch.optim.AdamW([{"params": loop_p, "lr": args.lr},
                                 {"params": head_p, "lr": args.lr_head}], weight_decay=0.01)
    elif args.head_lora and args.solo_head:
        head_p = [p for p in joi.parameters() if p.requires_grad]
        opt = torch.optim.AdamW([{"params": head_p, "lr": args.lr_head}], weight_decay=0.01)
    elif args.head_lora:
        head_p = [p for p in joi.parameters() if p.requires_grad]
        loop_p = [p for p in loop.parameters() if p.requires_grad]
        opt = torch.optim.AdamW([{"params": loop_p, "lr": args.lr},
                                 {"params": head_p, "lr": args.lr_head}], weight_decay=0.01)
    else:
        opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    sched = None
    if args.warmup > 0:
        import math as _m
        from torch.optim.lr_scheduler import LambdaLR
        def lrf(st):
            if st < args.warmup:
                return max(1e-6, st / max(1, args.warmup))
            prog = (st - args.warmup) / max(1, args.steps - args.warmup)
            return args.min_lr_ratio + (1 - args.min_lr_ratio) * 0.5 * (1 + _m.cos(_m.pi * prog))
        sched = LambdaLR(opt, lrf)
    rng = random.Random(0)
    evaluate("init", ("pass1",) if args.solo_head else (("pass1", "loop") if (args.head or args.head_lora) else ("loop",)))
    t0 = time.time()
    for step in range(1, args.steps + 1):
        items = [train[i] for i in rng.sample(range(len(train)), args.bs)]
        if args.specaug:
            items = [(specaug(f), y, k) for f, y, k in items]
        opt.zero_grad(set_to_none=True)
        l2 = rnnt_batch(items, True)
        if args.solo_head:
            loss = rnnt_batch(items, False)
        elif args.head or args.head_lora:
            l1 = rnnt_batch(items, False)
            loss = 0.25 * l1 + 0.75 * l2 + args.margin * F.relu(l2 - l1.detach())
        else:
            loss = l2
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(trainable if not args.solo_head else [p for p in joi.parameters() if p.requires_grad], 1.0))
        opt.step()
        if sched is not None:
            sched.step()
        if step % 10 == 0:
            print(f"step {step} loss {float(loss):.3f} (l2 {float(l2):.3f}) gn {gn:.2f} |gate| {float(loop.gate.abs().max()):.4f} "
                  f"lam {float(loop.lam):.3f} eta {float(loop.eta):.3f} {time.time()-t0:.0f}s", flush=True)
        if step % args.eval_every == 0:
            evaluate(f"step{step}", ("pass1",) if args.solo_head else (("pass1", "loop") if (args.head or args.head_lora) else ("loop",)))
    evaluate("final", ("pass1",) if args.solo_head else (("pass1", "loop") if (args.head or args.head_lora) else ("loop",)))
    save_d = {"loop": loop.state_dict()}
    if args.head or args.head_lora:
        save_d["joiner"] = joi.state_dict()
        save_d["decoder"] = dec.state_dict()
    torch.save(save_d, os.path.join(HERE, "loop_rnnt_ckpt.pt"))
    print("saved loop_rnnt_ckpt.pt", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
