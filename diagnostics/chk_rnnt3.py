import torch, torch.nn.functional as F, math, itertools
import torchaudio.functional as AF
def lse(v):
    m=max(v); return m+math.log(sum(math.exp(x-m) for x in v))
torch.manual_seed(0)
T,U,V=6,3,5
logits=torch.randn(1,T,U+1,V)
y=torch.tensor([[1,3,2]],dtype=torch.int32)
L=float(AF.rnnt_loss(logits,y,torch.tensor([T],dtype=torch.int32),torch.tensor([U],dtype=torch.int32),blank=0,clamp=-1,reduction="none",fused_log_softmax=True))
logp=F.log_softmax(logits[0],dim=-1)
def brute(bt,bc,tt,tc):
    # row funcs
    R=lambda x: min(x,T-1) if x>=0 else 0
    NEG=-1e30; a=[[NEG]*(U+1) for _ in range(T+1)]; a[0][0]=0.0
    for t in range(T+1):
        for u in range(U+1):
            if t==0 and u==0: continue
            c=[]
            if t>0: c.append(a[t-1][u]+float(logp[R(bt(t)), min(U, max(0,bc(u))),0]))
            if u>0: c.append(a[t][u-1]+float(logp[R(tt(t)), max(0,tc(u)-1), int(y[0,u-1])]))
            a[t][u]=lse(c)
    return -a[T][U]
best=None
for bt in (lambda t:t-1,):
  for bc in (lambda u:u,):
    for tt in (lambda t:t-1, lambda t:t, lambda t:min(t,T-1)):
      for tc in (lambda u:u,):
        val=brute(bt,bc,tt,tc)
        print("bt=t-1 bc=u tt", tt(5), "->", round(val,4), "diff", round(abs(val-L),5))
print("torch", L)
