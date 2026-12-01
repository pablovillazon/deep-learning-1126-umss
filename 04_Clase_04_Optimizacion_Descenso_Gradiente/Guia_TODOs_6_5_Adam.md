---
lang: es
fontsize: 10pt
geometry: margin=2cm
mainfont: DejaVu Sans
monofont: DejaVu Sans Mono
colorlinks: true
header-includes:
  - \usepackage{fancyvrb}
  - \DefineVerbatimEnvironment{Highlighting}{Verbatim}{breaklines,commandchars=\\\{\\\}}
---

# Guía resuelta 6.5 — Adam

> **Guía de apoyo con soluciones consultables.** Lee el enunciado original, intenta resolverlo durante 5–10 minutos, compara con la pista y solo entonces consulta la **solución exacta para reemplazar el TODO**. Las respuestas son propuestas didácticas originales compatibles con el código revisado; **no son una transcripción de un solucionario oficial**.

**Cómo usarla:** abre el notebook original desde el enlace, ejecútalo en orden, busca la **celda indicada (contada desde 0)**, sustituye únicamente las líneas señaladas por el código propuesto, vuelve a ejecutar y escribe tu interpretación. Las celdas de texto de introducción que mencionan `TODO` no requieren reemplazo.


**Notebook oficial:** [6_5_Adam.ipynb](https://github.com/udlbook/udlbook/blob/main/Notebooks/Chap06/6_5_Adam.ipynb). **Objetivo:** comparar el descenso por gradiente simple, gradientes normalizados y Adam en un valle con curvaturas distintas. Este notebook ya define `loss`, `get_loss_gradient` y funciones de dibujo.

## Marco matemático

Para cada componente del gradiente $g_t$:

$$m_t=\beta m_{t-1}+(1-\beta)g_t,\qquad
v_t=\gamma v_{t-1}+(1-\gamma)g_t^2.$$

Los cuadrados son **elemento a elemento**. Se corrige el sesgo inicial:

$$\hat m_t=\frac{m_t}{1-\beta^t},\quad
\hat v_t=\frac{v_t}{1-\gamma^t},\quad
\phi_{t+1}=\phi_t-\alpha\frac{\hat m_t}{\sqrt{\hat v_t}+\varepsilon}.$$

La convención usa `beta=0.9` y `gamma=0.99` tal como están en la firma del notebook. Aquí $t=c_step+1$, para que el primer paso sea $t=1$.

### TODO 1 — Gradiente cuadrado; celda 9

**Ubicación:** reemplazar `v = np.ones_like(grad_path[:,0])`.

```python
v = m ** 2
```

**Lectura:** si una componente del gradiente es grande, su cuadrado también lo es. Esto prepara el escalado por componente.

### TODO 2 — Actualización normalizada; celda 9

**Ubicación:** reemplazar `grad_path[:,c_step+1] = grad_path[:,c_step]`.

```python
grad_path[:, c_step+1] = (
    grad_path[:, c_step] - alpha * m / (np.sqrt(v) + epsilon)
)
```

**Interpretación:** en cada dimensión dividimos por una escala basada en la magnitud del gradiente. No es Adam todavía: no hay promediado temporal ni corrección de sesgo.

### TODO 3 — Primer momento; celda 12

**Ubicación:** reemplazar `m = m`.

```python
m = beta * m + (1.0 - beta) * grad
```

### TODO 4 — Segundo momento; celda 12

**Ubicación:** reemplazar `v = v`.

```python
v = gamma * v + (1.0 - gamma) * (grad ** 2)
```

**Diferencia:** `m` conserva signo y dirección; `v` agrega magnitudes cuadradas y es no negativo.

### TODO 5 — Corrección de sesgo; celda 12

**Ubicación:** reemplazar `m_tilde = m` y `v_tilde = v`.

```python
t = c_step + 1
m_tilde = m / (1.0 - np.power(beta, t))
v_tilde = v / (1.0 - np.power(gamma, t))
```

**Razón:** ambos promedios comienzan en cero. Sin la corrección, sus primeras estimaciones estarían sesgadas hacia cero.

### TODO 6 — Regla de actualización Adam; celda 12

**Ubicación:** reemplazar `grad_path[:,c_step+1] = grad_path[:,c_step]`.

```python
grad_path[:, c_step+1] = (
    grad_path[:, c_step] - alpha * m_tilde /
    (np.sqrt(v_tilde) + epsilon)
)
```

**Nota práctica:** `epsilon=1e-20` sigue el notebook original; implementaciones de producción suelen emplear otros valores. No cambies el denominador a `np.sqrt(v_tilde + epsilon)` sin reconocer que sería una variante algebraicamente diferente.

## Ejemplo numérico de un paso

Supón una componente con $g_1=2$, $\beta=0.9$ y $\gamma=0.99$. Como $m_0=v_0=0$:

$$m_1=0.1(2)=0.2,\quad v_1=0.01(2^2)=0.04.$$

$$\hat m_1=\frac{0.2}{1-0.9}=2,\qquad\hat v_1=\frac{0.04}{1-0.99}=4.$$

Por eso, si $\varepsilon$ es despreciable, el desplazamiento resulta aproximadamente $-\alpha(2/\sqrt{4})=-\alpha$.

## Verificación y discusión

Ejecuta las celdas 10 y 13 después de insertar las soluciones. Compara `alpha=0.02`, `0.05` y `0.1`; para el descenso fijo compara también `0.08` frente a `1.0` como plantea el notebook. Registra si el trayecto oscila, se acerca al mínimo y qué dimensión avanza más rápido. Adam **no garantiza** converger al mínimo global de funciones no convexas.
