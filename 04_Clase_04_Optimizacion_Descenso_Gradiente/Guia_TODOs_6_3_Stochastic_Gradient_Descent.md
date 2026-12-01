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

# Guía resuelta 6.3 — Stochastic Gradient Descent

> **Guía de apoyo con soluciones consultables.** Lee el enunciado original, intenta resolverlo durante 5–10 minutos, compara con la pista y solo entonces consulta la **solución exacta para reemplazar el TODO**. Las respuestas son propuestas didácticas originales compatibles con el código revisado; **no son una transcripción de un solucionario oficial**.

**Cómo usarla:** abre el notebook original desde el enlace, ejecútalo en orden, busca la **celda indicada (contada desde 0)**, sustituye únicamente las líneas señaladas por el código propuesto, vuelve a ejecutar y escribe tu interpretación. Las celdas de texto de introducción que mencionan `TODO` no requieren reemplazo.


**Notebook oficial:** [6_3_Stochastic_Gradient_Descent.ipynb](https://github.com/udlbook/udlbook/blob/main/Notebooks/Chap06/6_3_Stochastic_Gradient_Descent.ipynb). **Objetivo:** comparar descenso completo con mini-batch en un modelo de Gabor no convexo.

## Qué optimizamos

El modelo se expresa mediante una sinusoide multiplicada por una envolvente gaussiana. La pérdida es **SSE**, calculada sobre el conjunto o sobre un mini-batch según la actualización:

$$L_{B}(\boldsymbol\phi)=\sum_{i\in B}(f(x_i;\boldsymbol\phi)-y_i)^2,\qquad\boldsymbol\phi\leftarrow\boldsymbol\phi-\alpha\nabla L_B.$$

En el notebook el gradiente de Gabor (`compute_gradient`) **ya existe** en la celda 15; no debes derivarlo de nuevo para completar los TODO.

### TODO 1 — `compute_loss`; celda 8

**Ubicación:** reemplazar `loss = 0`.

```python
pred_y = model(phi, data_x)
loss = np.sum((pred_y - data_y) ** 2)
```

**Comprobación:** en la celda 10 se espera aproximadamente **16.419** para los parámetros de prueba indicados.

### TODO 2 — Cambiar inicializaciones; celda 22 (experimento abierto)

El TODO es una instrucción de **experimentar**, no una función incompleta. Para ejecutarlo, vuelve a la celda 21 y modifica los dos parámetros de inicio, luego ejecuta desde ella. Por ejemplo, sustituye la inicialización por:

```python
phi_all[0, 0] = -1.5
phi_all[1, 0] = 8.5
```

Después prueba otra inicialización en una ejecución separada:

```python
phi_all[0, 0] = 3.5
phi_all[1, 0] = 6.5
```

**Cómo interpretar:** el modelo es no convexo; trayectorias que parten de valles diferentes pueden terminar en mínimos locales distintos. No atribuyas la diferencia a la tasa si modificaste únicamente los valores iniciales.

### TODO 3 — `gradient_descent_step_fixed_learning_rate`; celda 23

**Ubicación:** reemplazar `return phi` por estas dos líneas (manteniendo la firma de función):

```python
gradient = compute_gradient(data[0, :], data[1, :], phi)
phi = phi - alpha * gradient
return phi
```

**Explicación:** desaparece la búsqueda lineal. El tamaño de paso `alpha` se fija como hiperparámetro.

### TODO 4 — Variación de `alpha`; celda 25 (experimento abierto)

La celda 24 llama la función con `alpha=0.2`. Ejecútala **tres veces**, modificando únicamente ese valor:

```python
alpha = 0.02  # primera prueba: pasos pequeños
alpha = 0.2   # segunda prueba: valor original del notebook
alpha = 0.8   # tercera prueba: pasos grandes
```

Para aplicar cada prueba, cambia en la celda 24 `alpha=0.2` por el valor elegido y vuelve a ejecutar toda esa celda. Registra pérdida final y si la trayectoria es estable; estas tasas no garantizan el mismo comportamiento con distintas inicializaciones.

### TODO 5 — `stochastic_gradient_descent_step`; celda 26

**Ubicación:** reemplazar `return phi`. El notebook especifica una selección aleatoria **sin reemplazo dentro de cada paso**.

```python
n_data = data.shape[1]
batch_index = np.random.permutation(n_data)[:batch_size]
gradient = compute_gradient(data[0, batch_index],
                            data[1, batch_index], phi)
phi = phi - alpha * gradient
return phi
```

**Interpretación:** `batch_size=5` significa que cada paso utiliza 5 de las 30 observaciones. En pasos sucesivos pueden repetirse observaciones; no es exactamente un recorrido por épocas sin reemplazo global.

### TODO 6 — Pruebas de punto inicial, lote y pasos; celda 28 (experimento abierto)

La celda 27 define `n_steps=41`, `alpha=0.8`, `batch_size=5` y `phi_all[:,0]=[3.5,6.5]`. Haz experimentos aislados:

```python
# Experimento A: solo tamaño de lote
batch_size = 1
# Repetir con batch_size = 5 y batch_size = 30
```

Para ello añade la variable antes del bucle en la celda 27 y cambia la llamada a `batch_size=batch_size`. Repite también con `n_steps=100` y con `alpha=0.2`, **una variable por ejecución**. Usa `np.random.seed(1)` antes de cada experimento.

### TODO 7 — Learning-rate schedule; celda 29 (experimento con código)

**Objetivo:** reducir la tasa por un factor $\beta$ cada $M$ iteraciones:

$$\alpha_t=\alpha_0\beta^{\lfloor t/M\rfloor},\quad 0<\beta<1.$$

**Dónde insertar:** crea una copia de la celda 27; antes del bucle agrega `alpha0`, `beta` y `M`, y **dentro** del bucle sustituye la llamada a SGD por estas líneas:

```python
alpha0 = 0.8
beta = 0.5
M = 10
# Estas tres líneas van ANTES del bucle for

# Dentro del bucle: sustituye solo la llamada de actualización por:
alpha_t = alpha0 * beta ** (c_step // M)
phi_all[:, c_step+1:c_step+2] = stochastic_gradient_descent_step(
    phi_all[:, c_step:c_step+1], data,
    alpha=alpha_t, batch_size=5
)
```

**Comprobación:** `alpha_t` vale 0.8 en los pasos 0–9, 0.4 en 10–19, 0.2 en 20–29 y así sucesivamente. Este schedule es una extensión didáctica concreta del TODO original, que no fija valores de $\beta$ ni $M$.

## Preguntas de interpretación

¿Por qué el gradiente de un mini-batch no coincide siempre con el del conjunto? ¿Por qué `batch_size=30` se aproxima al gradiente completo, siempre que se mantengan las mismas convenciones de SSE? ¿Qué efecto produce reducir `alpha` durante el entrenamiento?
