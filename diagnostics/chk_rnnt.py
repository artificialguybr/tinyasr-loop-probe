import torch, torch.nn.functional as F
import torchaudio.functional as AF
torch.manual_seed(0)
T,U,V=5,2,4
logits=torch.randn(1,T,U+1,V)
y=torch.tensor([[1,3]],dtype=torch.int32)
lens=torch.tensor([T],dtype=torch.int32); tl=torch.tensor([U],dtype=torch.int32)
L=AF.rnnt_loss(logits, y, lens, tl, blank=0, clamp=-1, reduction="none", fused_log_softmax=True)
logp=F.log_softmax(logits[0],dim=-1)  # (T,U+1,V)
# brute
import itertools, math
def lse(vals):
    m=max(vals); return m+math.log(sum(math.exp(v-m) for v in vals))
alpha=[[-1e30]*(U+1) for _ in range(T+1)]
alpha[0][0]=0.0
for t in range(0,T+1):
    for u in range(0,U+1):
        if t==0 and u==0: continue
        cands=[]
        if t>0: cands.append(alpha[t-1][u]+float(logp[t-1,u,0]))
        if u>0: cands.append(alpha[t][u-1]+float(logp[t-1,u-1,int(y[0,u-1])]))
        alpha[t][u]=lse(cands) if cands else -1e30
print("torchaudio", float(L), "brute", -alpha[T][U])
