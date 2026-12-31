"""Greedy RNN-T decode with the original joiner/decoder: real WER for pass1 vs loop."""
import argparse, json, math, os
import numpy as np
import torch
from safetensors.torch import load_file
import loop_probe as lp
from decoder import Decoder
from joiner import Joiner

HERE = os.path.dirname(os.path.abspath(__file__)) or "."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(HERE, "loop_ckpt.pt"))
    ap.add_argument("--stack", type=int, default=4)
    ap.add_argument("--ntest", type=int, default=80)
    ap.add_argument("--lang", default="en_us")
    ap.add_argument("--lang-id", type=int, default=0)
    ap.add_argument("--snr", type=float, default=0.0, help="SNR in dB for additive white noise; 0 = clean")
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    emb, enc, lang, loop, _ = lp.build(stack=args.stack, r=8, device=dev)
    ck = torch.load(args.ckpt, map_location="cpu")
    loop.load_state_dict(ck["loop"])
    emb.eval(); enc.eval(); lang.eval(); loop.eval()
    emb, enc, lang, loop = emb.to(dev), enc.to(dev), lang.to(dev), loop.to(dev)
    sd = load_file(os.path.join(HERE, "model.safetensors"))
    dec = Decoder(vocab_size=4128, decoder_dim=512, blank_id=0, context_size=2)
    r = dec.load_state_dict({k.split(".", 1)[1]: v for k, v in sd.items() if k.startswith("decoder.")}, strict=False)
    print("dec missing", r.missing_keys[:5], "unexpected", r.unexpected_keys[:5], flush=True)
    joi = Joiner(encoder_dim=512, decoder_dim=512, joiner_dim=512, vocab_size=4128, num_durations=0)
    r = joi.load_state_dict({k.split(".", 1)[1]: v for k, v in sd.items() if k.startswith("joiner.")}, strict=False)
    print("joi missing", r.missing_keys[:5], "unexpected", r.unexpected_keys[:5], flush=True)
    dec.eval(); joi.eval(); dec.to(dev); joi.to(dev)
    from datasets import load_dataset
    te = load_dataset("google/fleurs", args.lang, split=args.split)
    test = [(np.asarray(te[i]["audio"]["array"], dtype=np.float32),
             te[i].get("raw_transcription") or te[i]["transcription"]) for i in range(args.ntest)]
    if args.snr > 0:
        rng = np.random.RandomState(0)
        noisy = []
        for w, t in test:
            n = rng.randn(*w.shape).astype(np.float32)
            p_sig = float(np.mean(w ** 2)); p_noi = float(np.mean(n ** 2)) + 1e-12
            scale = math.sqrt(p_sig / (p_noi * 10 ** (args.snr / 10.0)))
            noisy.append((w + n * scale, t))
        test = noisy
        print(f"noise SNR={args.snr} dB applied", flush=True)
    pieces = json.load(open(os.path.join(HERE, "tokens.json")))

    def detok(ids):
        s = "".join(pieces[i] for i in ids if i < len(pieces))
        return s.replace("▁", " ").strip()

    # the joiner only emits shared block + own language block (Rust model.rs joiner.out[k])
    SHARED, SIZE = 32, 1024
    if args.lang_id == 0:
        allowed = torch.arange(0, SHARED + SIZE, device=dev)
    else:
        allowed = torch.cat([torch.arange(0, SHARED),
                             torch.arange(SHARED + args.lang_id * SIZE, SHARED + (args.lang_id + 1) * SIZE)]).to(dev)

    @torch.no_grad()
    def decode(enc_out, ctx_size=2, max_sym=10):
        ctx = [0] * ctx_size
        out_dec = dec(torch.tensor([ctx], device=dev), need_pad=False)[0, 0]
        ep = joi.encoder_proj(enc_out)
        toks = []
        for t in range(enc_out.shape[0]):
            e = ep[t]
            for _ in range(max_sym):
                h = torch.tanh(e + joi.decoder_proj(out_dec))
                lg = joi.output_linear(h)[allowed]
                i = int(allowed[int(lg.argmax())])
                if i == 0:
                    break
                toks.append(i)
                ctx = ctx[1:] + [i]
                out_dec = dec(torch.tensor([ctx], device=dev), need_pad=False)[0, 0]
        return toks

    li = torch.tensor([args.lang_id], device=dev)
    for mode in ("pass1", "loop"):
        hyps, refs = [], []
        for w, txt in test:
            feats = lp.fbank(w)
            X = feats.unsqueeze(0).to(dev)
            lens = torch.tensor([feats.shape[0]], device=dev)
            o, ol = lp.encode(emb, lang, enc, X, lens, li, loop, use_loop=(mode == "loop"))
            hyps.append(detok(decode(o[0])))
            refs.append(txt)
        print(f"[{mode}] wer {lp.wer(refs, hyps):.2f} cer {lp.cer(refs, hyps):.2f}", flush=True)
        for r_, h_ in list(zip(refs, hyps))[:3]:
            print("  ref:", lp.norm_text(r_)[:90], flush=True)
            print("  hyp:", lp.norm_text(h_)[:90], flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
