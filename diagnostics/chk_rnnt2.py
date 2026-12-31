import torch, torch.nn.functional as F, math
import torchaudio.functional as AF

def lse(v):
    m=max(v); return m+math.log(sum(math.exp(x-m) for x in v))

torch.manual_seed(0)
T,U,V=12,4,6
logits=torch.randn(1,T,U+1,V)
y=torch.tensor([[1,3,5,2]],dtype=torch.int32)
L=float(AF.rnnt_loss(logits,y,torch.tensor([T],dtype=torch.int32),torch.tensor([U],dtype=torch.int32),blank=0,clamp=-1,reduction="none",fused_log_softmax=True))
logp=F.log_softmax(logits[0],dim=-1)  # (T,U+1,V)
def brute(variant):
    NEG=-1e30
    a=[[NEG]*(U+1) for _ in range(T+1)]
    a[0][0]=0.0
    for t in range(T+1):
        for u in range(U+1):
            if t==0 and u==0: continue
            cands=[]
            if t>0: cands.append(a[t-1][u]+float(logp[t-1,u,0]))
            if u>0:
                if variant=="A": cands.append(a[t][u-1]+float(logp[t-1,u-1,int(y[0,u-1])]))
                else: cands.append(a[t][u-1]+float(logp[min(t,T-1),u-1,int(y[0,u-1])]))
            a[t][u]=lse([c for c in cands if c>NEG/2]) if cands else NEG
    return -a[T][U]
print("torch", L, "A", brute("A"), "B", brute("B"))
