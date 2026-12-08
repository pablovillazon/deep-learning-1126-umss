## TODO 1
```
def forward(x,p):
    z1 = p['W1'] @ x + p['b1']
    h = np.maximum(0.0,z1)
    y_hat = p['W2'] @ h + p['b2']
    return y_hat, {'z1':z1,'h':h}
yhat,cache=forward(x_data,params)
```

## TODO 2
```
def mse(pred,y):
    return np.mean((pred-y)**2)
```

## TODO 3
```
def backward(x,y,p,cache,pred):
    n=x.shape[1]
    dY=2*(pred-y)/n
    dW2=dY @ cache['h'].T
    db2=np.sum(dY,axis=1,keepdims=True)
    dH=p['W2'].T @ dY
    dZ=dH*(cache['z1']>0)
    dW1=dZ @ x.T
    db1=np.sum(dZ,axis=1,keepdims=True)
    return {'W1':dW1,'b1':db1,'W2':dW2,'b2':db2}
```

## TODO 4
```
def numerical_gradients(x,y,p,eps=1e-5):
    out={}
    for key in p:
        out[key]=np.zeros_like(p[key])
        for idx in np.ndindex(p[key].shape):
            original=p[key][idx]
            p[key][idx]=original+eps
            plus=mse(forward(x,p)[0],y)
            p[key][idx]=original-eps
            minus=mse(forward(x,p)[0],y)
            p[key][idx]=original
            out[key][idx]=(plus-minus)/(2*eps)
    return out
```

## TODO 5
```
def update(p,g,eta):
    return {key:p[key]-eta*g[key] for key in p}
```

## TODO 6
```
current={k:v.copy() for k,v in params.items()}
history=[]
for epoch in range(600):
    pred,cache=forward(x_data,current)
    history.append(mse(pred,y_data))
    gs=backward(x_data,y_data,current,cache,pred)
    current=update(current,gs,0.01)
print('MSE inicial:',history[0], 'MSE final:',mse(forward(x_data,current)[0],y_data))
fig,axes=plt.subplots(1,2,figsize=(10,3.5))
axes[0].plot(history);axes[0].set(xlabel='Iteración',ylabel='MSE',title='Entrenamiento');axes[0].grid(alpha=.2)
axes[1].scatter(x_data.ravel(),y_data.ravel(),label='Real')
axes[1].plot(x_data.ravel(),forward(x_data,current)[0].ravel(),label='Predicho',marker='o')
axes[1].set(xlabel='x',ylabel='y',title='Ajuste final');axes[1].legend();axes[1].grid(alpha=.2)
plt.tight_layout();plt.show()
assert history[-1] < history[0]
```