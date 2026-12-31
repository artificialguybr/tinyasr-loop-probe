import torch, torch.nn.functional as F, math
dev="cuda" if torch.cuda.is_available() else "cpu"

def rnnt_loss_own(logits, targets, target_lens):
    # logits (B,T,U1,V) raw.
    # standard DP: alpha[t,u] = lse(alpha[t-1,u]+blank(t-1,u), alpha[t,u-1]+label(min(t,T-1),u-1))
    B, T, U1, V = logits.shape
    lse = torch.logsumexp(logits, dim=-1)                  # (B,T,U1)
    logp_b = logits[..., 0] - lse                           # (B,T,U1)
    U = U1 - 1
    yexp = targets.long()[:, None, :].expand(B, T, U)       # (B,T,U)
    lbl = (logits[:, :, :-1, :].gather(-1, yexp.unsqueeze(-1)).squeeze(-1)
           - lse[:, :, :-1])                                # (B,T,U)
    lbl = torch.cat([lbl, lbl[:, T - 1:T, :]], dim=1)      # (B,T+1,U) row T = row T-1
    # u=0: blank chain
    alpha_cols = []
    P0 = torch.zeros(B, T + 1, device=logits.device)
    P0[:, 1:] = torch.cumsum(logp_b[:, :, 0], dim=1)     # sum b[0..t-1]
    alpha_cols.append(P0)
    prev = P0
    for u in range(1, U1):
        # d[t] = alpha[t,u-1] + label(t,u-1)
        d = prev + lbl[:, :, u - 1]                      # (B,T+1)
        # P[t] = sum_{i<t} b[i,u]
        P = torch.zeros(B, T + 1, device=logits.device)
        P[:, 1:] = torch.cumsum(logp_b[:, :, u], dim=1)
        Q = d - P
        M = torch.logcumsumexp(Q, dim=1)                # lse over k<=t
        cur = P + M
        alpha_cols.append(cur)
        prev = cur
    alpha = torch.stack(alpha_cols, dim=2)               # (B,T+1,U1)
    out = alpha[torch.arange(B, device=logits.device), T, target_lens.long()]
    return -out.mean()

def brute(logits, targets, target_lens):
    B,T,U1,V = logits.shape
    logp = F.log_softmax(logits, -1)
    NEG=-1e30
    a=torch.full((B,U1),NEG,device=logits.device)
    rows=[]
    for t in range(T+1):
        cur=torch.full((B,U1),NEG,device=logits.device)
        for u in range(U1):
            if t==0 and u==0: cur[:,0]=0.0; continue
            terms=[]
            if t>0: terms.append(a[:,u]+logp[:,t-1,u,0])
            if u>0:
                r=min(t,T-1)
                y=targets[:,u-1].long()
                terms.append(cur[:,u-1]+logp[:,r,u-1].gather(1,y[:,None]).squeeze(1))
            cur[:,u]=torch.logsumexp(torch.stack(terms,0),0)
        a=cur
    out=a[torch.arange(B),target_lens.long()]
    return -out.mean()

torch.manual_seed(1)
for (T,U) in ((5,2),(9,4),(3,1)):
    B=2; V=5
    lg=torch.randn(B,T,U+1,V,device=dev)
    tg=torch.randint(1,V-1,(B,U),device=dev)
    tl=torch.tensor([U,U-1],device=dev)
    v1=rnnt_loss_own(lg,tg,tl); v2=brute(lg,tg,tl)
    print(T,U,float(v1),float(v2),float(abs(v1-v2)))
