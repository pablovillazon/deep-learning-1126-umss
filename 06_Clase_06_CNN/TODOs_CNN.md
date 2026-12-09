## TODO 1 — Normalizar, dividir y convertir a tensores
```
X = images / 16.0
X_train, X_test, y_train, y_test = train_test_split(
    X, labels, test_size=0.20, stratify=labels, random_state=SEED
)
X_train_t = torch.tensor(X_train, dtype=torch.float32).unsqueeze(1)
X_test_t = torch.tensor(X_test, dtype=torch.float32).unsqueeze(1)
y_train_t = torch.tensor(y_train, dtype=torch.long)
y_test_t = torch.tensor(y_test, dtype=torch.long)
train_loader = DataLoader(TensorDataset(X_train_t,y_train_t),batch_size=64,shuffle=True,
                          generator=torch.Generator().manual_seed(SEED))
test_loader = DataLoader(TensorDataset(X_test_t,y_test_t),batch_size=128,shuffle=False)
print('Train:',tuple(X_train_t.shape),'Test:',tuple(X_test_t.shape))
```


## TODO 2 — Implementar la CNN
```
class DigitCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1,8,kernel_size=3,padding=1)
        self.conv2 = nn.Conv2d(8,16,kernel_size=3,padding=1)
        self.pool = nn.MaxPool2d(2)
        self.fc = nn.Linear(16*2*2,10)
    def forward(self,x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = torch.flatten(x,start_dim=1)
        return self.fc(x)
```

## TODO 3 — Entrenar exactamente una época

```
def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss, correct, count = 0.0, 0, 0
    for xb,yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        logits = model(xb)
        loss = criterion(logits,yb)
        loss.backward()
        optimizer.step()
        n = yb.size(0)
        total_loss += loss.item() * n
        correct += (logits.argmax(dim=1) == yb).sum().item()
        count += n
    return total_loss/count, correct/count
```

## TODO 4 — Evaluación independiente

```
def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct, count = 0.0, 0, 0
    with torch.no_grad():
        for xb,yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = criterion(logits,yb)
            n = yb.size(0)
            total_loss += loss.item()*n
            correct += (logits.argmax(dim=1) == yb).sum().item()
            count += n
    return total_loss/count, correct/count
```

## TODO 5 — Matriz de confusión y análisis de errores

```
model.eval()
with torch.no_grad():
    test_logits = model(X_test_t.to(device))
    predicted = test_logits.argmax(dim=1).cpu().numpy()
cm = confusion_matrix(y_test, predicted, labels=np.arange(10))
fig,ax=plt.subplots(figsize=(7,6))
ConfusionMatrixDisplay(confusion_matrix=cm,display_labels=np.arange(10)).plot(ax=ax,cmap='Blues',colorbar=False)
plt.title('Matriz de confusión — conjunto de test');plt.tight_layout();plt.show()
print(classification_report(y_test,predicted,zero_division=0))
```

## TODO 6 — Explicar una predicción individual
```
index = 0 #Variar este valor para tener diferentes casos
model.eval()
with torch.no_grad():
    logits_one = model(X_test_t[index:index+1].to(device))
    probs_one = torch.softmax(logits_one,dim=1)[0].cpu().numpy()
pred_one = int(np.argmax(probs_one))
fig,axs=plt.subplots(1,2,figsize=(9,3))
axs[0].imshow(X_test[index],cmap='gray_r',vmin=0,vmax=1)
axs[0].set_title(f'Real={int(y_test[index])} | Predicha={pred_one}');axs[0].axis('off')
axs[1].bar(np.arange(10),probs_one);axs[1].set_xticks(np.arange(10));axs[1].set_ylim(0,1);axs[1].set_title('Probabilidades softmax')
plt.tight_layout();plt.show()
print('Logits:',np.round(logits_one.cpu().numpy()[0],3),'Suma probabilidades:',probs_one.sum())
```
