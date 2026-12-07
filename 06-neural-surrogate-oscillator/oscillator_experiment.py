import numpy as np
import torch
from torch import nn
import matplotlib.pyplot as plt
import time

torch.manual_seed(42)
torch.set_num_threads(2)
rng=np.random.default_rng(42)
def sample(n):
    return np.column_stack([rng.uniform(0,5,n),rng.uniform(0.5,2,n),rng.uniform(0.1,0.8,n),rng.uniform(1,5,n)]).astype('float32')
def exact(a):
    t,m,c,k=a.T
    g=c/(2*m); w=np.sqrt(k/m-g*g)
    return np.exp(-g*t)*(np.cos(w*t)+g/w*np.sin(w*t))
def features(a): return torch.tensor((a-np.array([2.5,1.25,.45,3],dtype='float32'))/np.array([2.5,.75,.35,2],dtype='float32'))
a=sample(24000); X=features(a); y=torch.tensor(exact(a))[:,None]
model=nn.Sequential(nn.Linear(4,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,1))
opt=torch.optim.Adam(model.parameters(),lr=.002)
start=time.perf_counter()
for epoch in range(100):
    for idx in torch.randperm(len(X)).split(512):
        loss=(model(X[idx])-y[idx]).square().mean(); opt.zero_grad(); loss.backward(); opt.step()
print('training seconds',time.perf_counter()-start)
b=sample(5000)
with torch.no_grad(): p=model(features(b)).numpy().ravel()
e=p-exact(b); print('MAE',abs(e).mean(),'RMSE',np.sqrt(np.mean(e**2)),'max',abs(e).max())
t=np.linspace(0,5,301,dtype='float32'); z=np.column_stack([t,np.ones_like(t),np.full_like(t,.4),np.full_like(t,4)])
with torch.no_grad(): pred=model(features(z)).numpy().ravel()
print('trajectory RMSE',np.sqrt(np.mean((pred-exact(z))**2)))
plt.plot(t,exact(z),label='Analytical solution'); plt.plot(t,pred,'--',label='Neural surrogate'); plt.xlabel('Time (s)'); plt.ylabel('Displacement (m)'); plt.title('Damped oscillator: m=1 kg, c=0.4 Ns/m, k=4 N/m'); plt.legend(); plt.grid(alpha=.2); plt.tight_layout(); plt.savefig('oscillator_result.png',dpi=180)
