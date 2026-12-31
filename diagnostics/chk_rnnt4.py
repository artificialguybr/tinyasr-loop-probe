import torch, torch.nn.functional as F, math, itertools
import torchaudio.functional as AF
def lse(v):
    m=max(v); return m+math.log(sum(math.exp(x-m) for x in v))
torch.manual_seed(0)
T,U,V=5,2,5
logits=torch.randn(1,T,U+1,V)
y=torch.tensor([[1,3]],dtype=torch.int32)
L=float(AF.rnnt_loss(logits,y,torch.tensor([T],dtype=torch.int32),torch.tensor([U],dtype=torch.int32),blank=0,clamp=-1,reduction="none",fused_log_softmax=True))
logp=F.log_softmax(logits[0],dim=-1).tolist()
def brute(brow, trow, tcol):
    NEG=-1e30; a=[[NEG]*(U+1) for _ in range(T+1)]; a[0][0]=0.0
    for t in range(T+1):
        for u in range(U+1):
            if t==0 and u==0: continue
            c=[]
            if t>0:
                r=brow(t); cc=tcol  # blank col = u
                c.append(a[t-1][u]+logp[max(0,min(T-1,r))][max(0,min(U,tcol(u)))] if False else a[t-1][u]+logp[max(0,min(T-1,r))][u][0])
            if u>0:
                r=trow(t); cc=tcol(u)-1
                rr=max(0,min(T-1,r)); c.append(a[t][u-1]+logp[rr][max(0,min(U,cc))][int(y[0,u-1])])
            a[t][u]=lse(c)
    return -a[T][U]
rows={'t-1':lambda t:t-1,'t':lambda t:t,'min(t,T-1)':lambda t:min(t,T-1),'max(t-1,0)':lambda t:max(t-1,0)}
cols={'u':lambda u:u,'u-1':lambda u:u-1,'clip u':lambda u:min(u,U)}
for bn,bf in rows.items():
  for tn,tf in rows.items():
    for cn,cf in cols.items():
      v=brute(bf,tf,cf)
      if abs(v-L)<5e-3: print("MATCH",bn,tn,cn, v, L)
print("torch",L)
# print a few values
for bn,bf in rows.items():
  for tn,tf in rows.items():
      v=brute(bf,tf,lambda u:u)
      print(bn,tn,round(v,3),round(abs(v-L),3))
