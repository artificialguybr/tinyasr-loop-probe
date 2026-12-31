import os, json, random, numpy as np, torch
import torch.nn.functional as F
import torchaudio.functional as AF
import sentencepiece as spm
from safetensors.torch import load_file
import loop_probe as lp
from decoder import Decoder
from joiner import Joiner
from datasets import load_dataset
HERE = os.path.dirname(os.path.abspath(__file__)) or "."
dev = "cpu"
SHARED, SIZE = 32, 1024; VEN = SHARED + SIZE
emb, enc, lang, loop, _ = lp.build(stack=4, r=8, device=dev)
sd = load_file(os.path.join(HERE, "model.safetensors"))
dec = Decoder(4128, 512, 0, 2); dec.load_state_dict({k.split(".",1)[1]: v for k,v in sd.items() if k.startswith("decoder.")})
joi = Joiner(512,512,512,4128,0); joi.load_state_dict({k.split(".",1)[1]: v for k,v in sd.items() if k.startswith("joiner.")})
for m in (emb, enc, lang, dec, joi): m.eval()
for p in list(emb.parameters())+list(enc.parameters())+list(lang.parameters()): p.requires_grad_(False)
sp = spm.SentencePieceProcessor(model_file=os.path.join(HERE, "tok_en.model"))
def toks(t): return [SHARED + i for i in sp.encode(lp.norm_text(t))]
def logits_for(o, y):
    U=len(y); full=[0,0]+y
    win=torch.tensor([[full[u],full[u+1]] for u in range(U+1)])
    dout=dec(win, need_pad=False).squeeze(1)
    e=joi.encoder_proj(o); d=joi.decoder_proj(dout)
    h=torch.tanh(e[:,None,:]+d[None,:,:])
    return joi.output_linear(h)[..., :VEN].contiguous()
te = load_dataset("google/fleurs","en_us",split="train")
items=[]
for i in range(20):
    w=np.asarray(te[i]["audio"]["array"],dtype=np.float32)
    t=te[i].get("raw_transcription") or te[i]["transcription"]
    items.append((lp.fbank(w).float(), toks(t)))
def loss_for(use_loop, ck=None):
    if ck is not None:
        loop.load_state_dict(ck["loop"])
    elif os.path.exists("/tmp/zero_init.pt"):
        loop.load_state_dict(torch.load("/tmp/zero_init.pt")["loop"])
    tot=0.0
    with torch.no_grad():
        for f, y in items[:10]:
            X=f.unsqueeze(0); l=torch.tensor([f.shape[0]]); li=torch.zeros(1,dtype=torch.long)
            o, ol = lp.encode(emb, lang, enc, X, l, li, loop, use_loop=use_loop)
            lg=logits_for(o[0,:int(ol[0])], y)
            tgt=torch.tensor([y],dtype=torch.int32); tl=torch.tensor([len(y)],dtype=torch.int32)
            tot += float(AF.rnnt_loss(lg.unsqueeze(0).float(), tgt, ol.int(), tl, blank=0, clamp=-1, reduction="mean", fused_log_softmax=True))
    return tot/10
print("pass1 loss", loss_for(False))
ck = torch.load(os.path.join(HERE, "loop_rnnt_ckpt.pt"), map_location="cpu")
print("loop ckpt loss", loss_for(True, ck))
