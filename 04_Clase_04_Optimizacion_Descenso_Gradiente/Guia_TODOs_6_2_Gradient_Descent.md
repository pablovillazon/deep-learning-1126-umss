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

# Guía resuelta 6.2 — Gradient Descent

> **Guía de apoyo con soluciones consultables.** Lee el enunciado original, intenta resolverlo durante 5–10 minutos, compara con la pista y solo entonces consulta la **solución exacta para reemplazar el TODO**. Las respuestas son propuestas didácticas originales compatibles con el código revisado; **no son una transcripción de un solucionario oficial**.

**Cómo usarla:** abre el notebook original desde el enlace, ejecútalo en orden, busca la **celda indicada (contada desde 0)**, sustituye únicamente las líneas señaladas por el código propuesto, vuelve a ejecutar y escribe tu interpretación. Las celdas de texto de introducción que mencionan `TODO` no requieren reemplazo.


**Notebook oficial:** [6_2_Gradient_Descent.ipynb](https://github.com/udlbook/udlbook/blob/main/Notebooks/Chap06/6_2_Gradient_Descent.ipynb). **Objetivo:** ajustar una recta a 12 observaciones minimizando **SSE**. Las celdas se enumeran desde cero.

## Fundamento del modelo y de la pérdida

$$\hat y_i=\phi_0+\phi_1x_i,\qquad L(\phi_0,\phi_1)=\sum_{i=1}^{N}(\hat y_i-y_i)^2.$$

La derivada del error cuadrático respecto al sesgo vale $2(\hat y_i-y_i)$ y respecto a la pendiente vale $2x_i(\hat y_i-y_i)$. Por tanto:

$$\frac{\partial L}{\partial\phi_0}=2\sum_i(\hat y_i-y_i),\qquad\frac{\partial L}{\partial\phi_1}=2\sum_i x_i(\hat y_i-y_i).$$

**Atención:** el notebook emplea **SSE (suma)**, no MSE (promedio). Si divides los gradientes por $N$, modificas su escala y ya no reproduces los valores esperados.

### TODO 1 — Función `compute_loss`; celda 8

**Ubicación:** reemplazar `pred_y = 0` y `loss = 0`.

**Pista:** calcula primero la recta predicha, luego el residuo y por último la suma de cuadrados.

```python
pred_y = model(phi, data_x)
loss = np.sum((pred_y - data_y) ** 2)
```

**Comprobación:** la **celda 10** contiene una referencia numérica del notebook: para $\phi=(0.6,-0.2)$, SSE debe aproximarse a **12.367**. Es normal ver pequeñas diferencias por redondeo.

### TODO 2 — Función `compute_gradient`; celda 15

**Ubicación:** reemplazar `dl_dphi0 = 0.0` y `dl_dphi1 = 0.0`.

```python
pred_y = phi[0] + phi[1] * data_x
residual = pred_y - data_y
dl_dphi0 = 2.0 * np.sum(residual)
dl_dphi1 = 2.0 * np.sum(residual * data_x)
```

**Por qué funciona:** `phi` es un vector columna de dos filas; NumPy puede producir arrays de tamaño 1 y la función los combina en un array `(2,1)`. La **celda 17** compara el gradiente analítico con diferencias finitas y ambas estimaciones deben ser próximas.

**Diferencias finitas:**

$$\frac{\partial L}{\partial\phi_j}\approx\frac{L(\boldsymbol\phi+\delta\mathbf e_j)-L(\boldsymbol\phi)}{\delta}.$$

### TODO 3 — `gradient_descent_step`; celda 20

**Ubicación:** reemplazar el `return phi` que deja los parámetros intactos. Mantener la firma de la función.

```python
gradient = compute_gradient(data[0, :], data[1, :], phi)
alpha = line_search(data, model, phi, gradient)
phi = phi - alpha * gradient
return phi
```

**Interpretación:** `line_search` ya está definida en la celda 19 y explora $\phi-\alpha\nabla L$. El signo negativo **se aplica al actualizar**; no vuelvas a negarlo al pasar el gradiente. Si los parámetros no cambian, revisa que la función reemplace realmente el `return` original.

## Experimentos guiados

1. Ejecuta la **celda 21**: compara la recta inicial y final, el recorrido de los parámetros y el valor SSE.
2. Modifica únicamente el punto de inicio $\phi$ (por ejemplo `(1.0, 0.0)`), y predice qué cambia en la trayectoria.
3. Explica por qué la dirección de descenso es el **negativo** del gradiente.
4. Diferencia la variable `alpha` elegida por búsqueda lineal del coeficiente de la función de pérdida.

## Problemas frecuentes

- Si el test da 0 en lugar de 12.367, `compute_loss` sigue siendo un marcador vacío.
- Si el gradiente numérico y el analítico discrepan mucho, revisa el factor 2 y el signo del residuo.
- La visualización de contornos emplea **SSE**, así que interpretar sus colores como MSE sería incorrecto.
