import os, json, numpy as np, torch
import loop_probe as lp
from decoder import Decoder
from joiner import Joiner
from safetensors.torch import load_file
from datasets import load_dataset
HERE = os.path.dirname(os.path.abspath(__file__)) or "."
dev = "cuda"
emb, enc, lang, loop, _ = lp.build(stack=4, r=8, device=dev)
sd = load_file(os.path.join(HERE, "model.safetensors"))
dec = Decoder(vocab_size=4128, decoder_dim=512, blank_id=0, context_size=2)
dec.load_state_dict({k.split(".",1)[1]: v for k,v in sd.items() if k.startswith("decoder.")})
joi = Joiner(512,512,512,4128,0)
joi.load_state_dict({k.split(".",1)[1]: v for k,v in sd.items() if k.startswith("joiner.")})
for m in (emb,enc,lang,dec,joi,loop): m.to(dev).eval()
for p in loop.parameters(): p.requires_grad_(False)
te = load_dataset("google/fleurs","en_us",split="test")
ts = [te[i]["audio"]["array"] for i in (0,1)]
fs = [lp.fbank(np.asarray(t, dtype=np.float32)).float() for t in ts]
L = [f.shape[0] for f in fs]
print("lens", L)
with torch.no_grad():
    o1, l1 = lp.encode(emb, lang, enc, fs[0].unsqueeze(0).to(dev), torch.tensor([L[0]], device=dev), torch.tensor([0], device=dev), loop, use_loop=False)
    X = torch.zeros(2, max(L), 80, device=dev)
    X[0,:L[0]] = fs[0].to(dev); X[1,:L[1]] = fs[1].to(dev)
    ob, lb = lp.encode(emb, lang, enc, X, torch.tensor(L, device=dev), torch.zeros(2, dtype=torch.long, device=dev), loop, use_loop=False)
    d = (o1[0] - ob[0, :o1.shape[1]]).abs()
    print("l1", l1.tolist(), "lb", lb.tolist(), "maxdiff", float(d.max()), "meandiff", float(d.mean()))
    print("shapes", o1.shape, ob.shape)
