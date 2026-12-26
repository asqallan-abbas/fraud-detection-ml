import numpy as np
rng=np.random.default_rng(3); n=4000
amount=rng.lognormal(3,1,n); hour=rng.integers(0,24,n); velocity=rng.poisson(2,n); foreign=rng.binomial(1,0.08,n)
logit=-4+0.004*amount+0.35*velocity+1.6*foreign+((hour<5)*0.9)
prob=1/(1+np.exp(-logit)); y=rng.binomial(1,prob)
X=np.column_stack([amount/100,hour/24,velocity,foreign,np.ones(n)])
split=3000; Xtr,ytr,Xte,yte=X[:split],y[:split],X[split:],y[split:]
w=np.zeros(5)
for epoch in range(500):
    p=1/(1+np.exp(-Xtr@w)); weights=np.where(ytr==1,8,1); grad=Xtr.T@((p-ytr)*weights)/len(ytr)+0.001*w; w-=0.5*grad
scores=1/(1+np.exp(-Xte@w))
for th in [0.2,0.35,0.5]:
    pred=(scores>=th).astype(int)
    tp=int(((pred==1)&(yte==1)).sum()); fp=int(((pred==1)&(yte==0)).sum()); fn=int(((pred==0)&(yte==1)).sum())
    prec=tp/(tp+fp+1e-9); rec=tp/(tp+fn+1e-9); f1=2*prec*rec/(prec+rec+1e-9)
    print(f"threshold {th}: precision {prec:.3f} recall {rec:.3f} F1 {f1:.3f} fraud_rate {yte.mean():.3f}")
print("feature_weights amount,hour,velocity,foreign,bias:",np.round(w,3))
