### TODO 1 — Productos Q, K y V
```
H = torch.tensor([[1.,0.],[0.,1.],[1.,1.]])
Wq = torch.tensor([[1.,0.],[0.,1.]])
Wk = torch.tensor([[1.,0.],[0.,1.]])
Wv = torch.tensor([[1.,2.],[0.,1.]])
Q = H @ Wq
K = H @ Wk
V = H @ Wv
assert Q.shape == K.shape == V.shape == (3,2)
print('Q=\n',Q,'\nK=\n',K,'\nV=\n',V)
```

### TODO 2 — Scaled dot-product attention
```
scores = Q @ K.T / math.sqrt(Q.shape[-1])
A = torch.softmax(scores,dim=-1)
C = A @ V
assert scores.shape == (3,3) and C.shape == (3,2)
assert torch.allclose(A.sum(-1),torch.ones(3),atol=1e-6)
print('Atencion sin mascara:\n',A)
plt.figure(figsize=(4,3));plt.imshow(A.detach(),vmin=0,vmax=1,cmap='viridis');plt.colorbar();plt.xlabel('Token atendido j');plt.ylabel('Token consulta i');plt.title('Atencion sin mascara');plt.show()
```

### TODO 3 — Máscara causal 
```
mask = torch.triu(torch.ones(3,3,dtype=torch.bool),diagonal=1)
masked_scores = scores.masked_fill(mask,-1e9)
A_causal = F.softmax(masked_scores,dim=-1)
assert mask.shape == (3,3) and mask.dtype == torch.bool
assert (A_causal[mask] < 1e-6).all()
assert torch.allclose(A_causal.sum(-1),torch.ones(3),atol=1e-6)
print('Atencion causal:\n',A_causal)

```

### TODO 4 — Construcción del mini modelo de atención 
```
class MiniGenerador(nn.Module):
    def __init__(self, vocab=VOCAB, d=24, seq_len=SEQ_LEN):
        super().__init__()
        self.d=d
        self.tok=nn.Embedding(vocab,d)
        self.pos=nn.Embedding(seq_len,d)
        self.q=nn.Linear(d,d,bias=False)
        self.k=nn.Linear(d,d,bias=False)
        self.v=nn.Linear(d,d,bias=False)
        self.proj=nn.Linear(d,d)
        self.norm=nn.LayerNorm(d)
        self.head=nn.Linear(d,vocab)

    def forward(self,x):
        B,T=x.shape
        h = self.tok(x)+self.pos(torch.arange(T,device=x.device))
        q = self.q(h)
        k = self.k(h)
        v = self.v(h)
        scores = (q @ k.transpose(-1,-2)) / math.sqrt(self.d)
        mask = torch.triu(torch.ones(T,T,device=x.device,dtype=torch.bool),diagonal=1)
        att = F.softmax(scores.masked_fill(mask,-1e9),dim=-1)
        context = att @ v
        h = self.norm(h+self.proj(context))
        logits = self.head(h)
        return logits,att

model=MiniGenerador().to(DEVICE)
logits,att=model(Xtrain[:3])
assert logits.shape==(3,SEQ_LEN,VOCAB)
assert att.shape==(3,SEQ_LEN,SEQ_LEN)
assert (att[0].triu(1)<1e-6).all()
print('Parámetros entrenables:',sum(p.numel() for p in model.parameters()))
```

### TODO 5 — Entrenar y evaluar
```
optimizer=torch.optim.Adam(model.parameters(),lr=0.015)
losses=[];accuracies=[]
EPOCHS=10
for epoch in range(EPOCHS):
    model.train()
    order=torch.randperm(len(Xtrain))
    batch_losses=[]
    for ids in order.split(128):
        xb=Xtrain[ids].to(DEVICE);yb=Ytrain[ids].to(DEVICE)
        logits,_=model(xb)
        loss=F.cross_entropy(logits[:,1:,:].reshape(-1,VOCAB),yb[:,1:].reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        batch_losses.append(loss.item())
    model.eval()
    with torch.no_grad():
        outputs,_=model(Xtest.to(DEVICE))
        acc=(outputs[:,1:].argmax(-1)==Ytest[:,1:].to(DEVICE)).float().mean().item()
    losses.append(float(np.mean(batch_losses)));accuracies.append(acc)
    print(f'Época {epoch+1:02d} | CE {losses[-1]:.4f} | Accuracy test {acc:.3f}')
plt.figure(figsize=(6,3));plt.plot(losses,marker='o');plt.xlabel('Época');plt.ylabel('Cross-Entropy entrenamiento');plt.title('Evolución de la pérdida');plt.grid(alpha=.3);plt.show()
assert len(losses)==EPOCHS and len(accuracies)==EPOCHS
```

### TODO 6 — Generación autoregresiva + visualización
```
@torch.no_grad()
def generar(model,prompt,pasos=10,temperatura=1.0,modo='greedy'):
    assert temperatura>0
    model.eval()
    tokens=list(prompt)
    for _ in range(pasos):
        contexto=torch.tensor([tokens[-SEQ_LEN:]],dtype=torch.long,device=DEVICE)
        logits,_=model(contexto)
        ultimos=logits[0,-1]/temperatura
        if modo=='greedy':
            siguiente=int(ultimos.argmax().item())
        elif modo=='sample':
            siguiente=int(torch.multinomial(F.softmax(ultimos,dim=-1),1).item())
        else:
            raise ValueError('modo debe ser greedy o sample')
        tokens.append(siguiente)
    return tokens

print('Generado:',generar(model,[2,5],pasos=10))
with torch.no_grad():
    _,att=model(torch.tensor([[2,5,2,5,2,5,2]],device=DEVICE))
plt.figure(figsize=(5,4));plt.imshow(att[0].detach().cpu(),vmin=0,vmax=1,cmap='viridis');plt.colorbar(label='Peso de atención');plt.xlabel('Clave / posición j');plt.ylabel('Consulta / posición i');plt.title('Atención causal aprendida');plt.show()
```