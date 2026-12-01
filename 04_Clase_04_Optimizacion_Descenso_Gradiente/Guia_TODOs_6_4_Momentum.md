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

# Guía resuelta 6.4 — Momentum y Nesterov

> **Guía de apoyo con soluciones consultables.** Lee el enunciado original, intenta resolverlo durante 5–10 minutos, compara con la pista y solo entonces consulta la **solución exacta para reemplazar el TODO**. Las respuestas son propuestas didácticas originales compatibles con el código revisado; **no son una transcripción de un solucionario oficial**.

**Cómo usarla:** abre el notebook original desde el enlace, ejecútalo en orden, busca la **celda indicada (contada desde 0)**, sustituye únicamente las líneas señaladas por el código propuesto, vuelve a ejecutar y escribe tu interpretación. Las celdas de texto de introducción que mencionan `TODO` no requieren reemplazo.


**Notebook oficial:** [6_4_Momentum.ipynb](https://github.com/udlbook/udlbook/blob/main/Notebooks/Chap06/6_4_Momentum.ipynb). **Objetivo:** comparar SGD, momentum clásico y una variante con evaluación adelantada del gradiente (Nesterov) para el modelo no convexo de Gabor.

## Fundamento

En este notebook la variable `momentum` acumula una media móvil exponencial del gradiente:

$$m_t=\beta m_{t-1}+(1-\beta)g_t,\qquad\phi_{t+1}=\phi_t-\alpha m_t.$$

`beta` controla cuánto peso se da al pasado; `alpha` controla el paso final. **Esta guía sigue esa convención con el factor `(1-beta)`**. Otras bibliotecas usan convenciones distintas; no mezcles sus valores de hiperparámetros sin verificar la ecuación.

### TODO 1 — Momentum clásico; celda 14

**Ubicación:** sustituir `momentum = np.zeros([2,1])` que aparece dentro del bucle, **no la inicialización previa**.

```python
momentum = beta * momentum + (1.0 - beta) * gradient
```

**Por qué:** en cada paso se mezclan el gradiente actual y los anteriores. Si sustituyes por cero, el algoritmo deja de actualizarse y queda inmóvil. La línea ya existente `phi_all[:,c_step+1:c_step+2] = ... - alpha * momentum` se mantiene tal como está.

### TODO 2 — Nesterov; celda 16

El notebook deja dos líneas a reemplazar. Para la variante de Nesterov con la convención anterior se estima el gradiente **en una posición adelantada** siguiendo la dirección acumulada:

$$\phi_{\text{lookahead}}=\phi_t-\alpha\beta m_{t-1},\qquad g_t=\nabla L_B(\phi_{\text{lookahead}}).$$

**Ubicación:** sustituye las dos líneas de marcadores bajo `TODO -- calculate Nesterov momentum`:

```python
phi_lookahead = phi_all[:, c_step:c_step+1] - alpha * beta * momentum
gradient = compute_gradient(data[0, batch_index],
                            data[1, batch_index], phi_lookahead)
momentum = beta * momentum + (1.0 - beta) * gradient
```

**Importante:** `phi_lookahead` utiliza el momentum **anterior**; luego se actualiza `momentum`. Mantén sin cambios la actualización ya escrita debajo del TODO. Esta es una implementación didáctica coherente de *look-ahead momentum*; Nesterov tiene varias convenciones algebraicamente relacionadas, por lo que resultados numéricos pueden diferir entre textos y librerías.

## Comprobación y experimentación

1. Ejecuta el SGD base (celda 12), momentum (14) y Nesterov (16) con la misma inicialización, `np.random.seed(1)`, `alpha=0.6`, `beta=0.6`, `batch_size=5` y `n_steps=81`.
2. Compara **pérdida final**, trayectoria, oscilaciones y estabilidad. No esperes que Nesterov gane siempre: el propio notebook advierte que en este caso particular puede no mejorar.
3. Repite `beta=0.0`, `beta=0.6` y `beta=0.9`, manteniendo todo lo demás.

**Interpretación:** con `beta=0`, esta convención deja `momentum=gradient`; cuando `beta` es alto, el promedio recuerda más las direcciones anteriores pero se adapta más lentamente a cambios bruscos.
