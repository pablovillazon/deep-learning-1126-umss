# Clase 4 — Optimización y descenso por gradiente

**Base bibliográfica:** Simon J. D. Prince, *Understanding Deep Learning*, capítulo 6. **Origen de notebooks:** repositorio oficial [`udlbook/udlbook`](https://github.com/udlbook/udlbook/tree/main/Notebooks/Chap06). Material complementario original en español; los notebooks del autor se mantienen sin modificaciones.

**Ruta didáctica común:** problema → función objetivo → símbolos → cálculo → predicción → ejecución → análisis de cambios → evidencias. Las celdas marcadas `TODO` deben completarse en una copia personal del notebook, no en el original del autor.

# Guía del notebook 6.5: Gradientes normalizados y Adam

**Notebook oficial:** [6_5_Adam.ipynb](https://github.com/udlbook/udlbook/blob/main/Notebooks/Chap06/6_5_Adam.ipynb)  
**Abrir en Google Colab:** [6_5_Adam.ipynb](https://colab.research.google.com/github/udlbook/udlbook/blob/main/Notebooks/Chap06/6_5_Adam.ipynb)

## 1. Motivación
El notebook utiliza una **función de pérdida sintética en dos parámetros** que cambia más rápidamente en una coordenada que en la otra. Contrasta descenso por gradiente con paso fijo, actualización por gradientes normalizados y Adam. El propósito es comprender la adaptación **por componente**; no se entrena una red profunda real en este ejercicio.

## 2. Ecuaciones y significado de símbolos
Sea $g_t=\nabla L(\phi_t)$, con momentos inicialmente nulos:

$$m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,$$
$$v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2,$$
$$\hat m_t=\frac{m_t}{1-\beta_1^t},\qquad\hat v_t=\frac{v_t}{1-\beta_2^t},$$
$$\phi_{t+1}=\phi_t-\alpha\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}.$$

El cuadrado y la raíz son **elemento a elemento**. $m$ recoge tendencia de gradientes; $v$ su magnitud cuadrática; la corrección compensa el inicio en cero; $\epsilon$ evita inestabilidad al dividir. En el notebook **`beta` ≡ $\beta_1$**, **`gamma` ≡ $\beta_2$**. Los valores allí definidos por defecto son `beta=0.9`, `gamma=0.99`, `epsilon=1e-20` (distinguirlos de otras bibliotecas).

## 3. Ejemplo numérico del primer paso
Con $g_1=-6$, $\beta_1=0.9$, $\beta_2=0.99$, $\alpha=0.05$, $m_0=v_0=0$:

- $m_1=(1-0.9)(-6)=-0.6$.
- $v_1=(1-0.99)(36)=0.36$.
- $\hat m_1=-0.6/(1-0.9)=-6$.
- $\hat v_1=0.36/(1-0.99)=36$.
- $\Delta\phi\approx-0.05(-6)/(\sqrt{36}+\epsilon)=+0.05$.

Esta aritmética ilustra la fórmula; el notebook trabaja con dos parámetros.

## 4. Recorrido detallado del notebook
1. Ejecuta la función `loss(phi0,phi1)` y su gradiente por diferencias finitas centradas (`get_loss_gradient`). Identifica las variables $\phi_0$ y $\phi_1$.
2. Genera contornos con `get_loss_function_for_plot` y observa el valle de curvaturas desiguales.
3. Compara descenso por gradiente: `alpha=0.08` con 200 pasos frente a `alpha=1.0` con 40 pasos. Interpreta avance lento vs oscilación.
4. Completa los `TODO` de `normalized_gradients`: gradiente cuadrado y regla de actualización usando `epsilon`.
5. Observa que el paso normalizado puede oscilar sin converger exactamente; explica el fenómeno.
6. Completa `adam`: momento 1, momento 2, estimadores corregidos `m_tilde`, `v_tilde` y regla de actualización.
7. Ejecuta la comparación con `alpha=0.05`, 60 pasos y parámetros del notebook. Documenta la posición final y pérdida.

## 5. Experimentos para entregar
- **A:** comparar GD lento y rápido indicando en qué dirección se observan oscilaciones.
- **B:** cambiar `alpha` de Adam y discutir sensibilidad.
- **C:** variar `beta` y `gamma` por separado; argumentar cuál controla la dirección y cuál el reescalamiento.
- **D:** retirar temporalmente la corrección de sesgo (en copia personal) y observar primeros pasos; restaurar después.

## 6. Errores comunes
Confundir `beta` con learning rate; olvidar corrección de sesgo; aplicar gradiente al cuadrado como norma escalar y no componente a componente; tomar $\epsilon=0$ cuando el denominador podría anularse; concluir que Adam garantiza un mínimo global.

**Entrega:** código completado y ejecutado, tabla de comparación, 2–3 gráficos, justificación matemática de los cuatro bloques TODO y reflexión final.

---
**Fuente consultada:** estructura, celdas y consignas `TODO` del notebook oficial en la rama `main` (consulta realizada el 28/11/2026).
