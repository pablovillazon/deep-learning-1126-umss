# Clase 4 — Optimización y descenso por gradiente

**Base bibliográfica:** Simon J. D. Prince, *Understanding Deep Learning*, capítulo 6. **Origen de notebooks:** repositorio oficial [`udlbook/udlbook`](https://github.com/udlbook/udlbook/tree/main/Notebooks/Chap06). Material complementario original en español; los notebooks del autor se mantienen sin modificaciones.

**Ruta didáctica común:** problema → función objetivo → símbolos → cálculo → predicción → ejecución → análisis de cambios → evidencias. Las celdas marcadas `TODO` deben completarse en una copia personal del notebook, no en el original del autor.

# Guía del notebook 6.3: GD, SGD y mini-batches sobre un modelo Gabor

**Notebook oficial:** [6_3_Stochastic_Gradient_Descent.ipynb](https://github.com/udlbook/udlbook/blob/main/Notebooks/Chap06/6_3_Stochastic_Gradient_Descent.ipynb)  
**Abrir en Google Colab:** [6_3_Stochastic_Gradient_Descent.ipynb](https://colab.research.google.com/github/udlbook/udlbook/blob/main/Notebooks/Chap06/6_3_Stochastic_Gradient_Descent.ipynb)

## 1. Problema del notebook
Se trabaja con **30 pares** de datos y un modelo Gabor oscilatorio-no lineal:

$$f(x;\boldsymbol\phi)=\sin(z)\exp(-z^2/32),\qquad z=\phi_0+0.06\phi_1x.$$

El parámetro $\phi_0$ desplaza la fase; $\phi_1$ modifica la frecuencia aparente. Este paisaje puede tener varios mínimos locales: la convergencia depende del punto inicial.

## 2. Objetivo y gradientes
El notebook usa $L=\sum_i(f(x_i;\phi)-y_i)^2$ y dispone de funciones derivadas para ambos parámetros. Para entender de dónde provienen, utiliza $r_i=f_i-y_i$ y la regla de cadena:

$$\partial L/\partial\phi_j=2\sum_i r_i(\partial f_i/\partial\phi_j).$$

Con $f=\sin z\,e^{-z^2/32}$:

$$\frac{\partial f}{\partial z}=e^{-z^2/32}\left(\cos z-\frac z{16}\sin z\right),$$
$$\frac{\partial z}{\partial\phi_0}=1,\qquad\frac{\partial z}{\partial\phi_1}=0.06x.$$

Por tanto, $\partial f/\partial\phi_0=f'(z)$ y $\partial f/\partial\phi_1=0.06x f'(z)$.

## 3. Full batch frente a mini-batch
Para una pérdida media, un lote de $B$ ejemplos puede estimar el gradiente mediante $g_B=(1/B)\sum_{i\in\mathcal B}\nabla\ell_i$. **Cuidado:** en el código de este notebook, `compute_gradient` suma contribuciones para los índices seleccionados. El tamaño de lote altera la magnitud del gradiente, además de su variabilidad.

Una actualización con paso fijo es $\phi^+=\phi-\alpha g_B$ (o con el gradiente-suma definido por el código).

## 4. Recorrido de las celdas del autor
1. Inspecciona la forma de `data` y el modelo `model(phi,x)`.
2. Completa `compute_loss` y coteja el número de verificación presentado: **16.419** para los parámetros de prueba.
3. Examina `gabor_deriv_phi0`, `gabor_deriv_phi1` y las diferencias finitas.
4. Ejecuta la versión full batch con `gradient_descent_step_fixed_learning_rate`; modifica `alpha` y registra estabilidad.
5. Completa `stochastic_gradient_descent_step(phi,data,alpha,batch_size)`: selecciona índices de lote, calcula gradiente con ese subconjunto y actualiza parámetros.
6. Mantén `np.random.seed(1)` al comparar tamaños de lote; después cambia la semilla para examinar variabilidad.
7. Observa las gráficas sobre la superficie de pérdida: localiza zonas con oscilaciones y mínimos distintos.

## 5. Experimentos controlados
- **E1:** tasa $\alpha$ pequeña, intermedia y grande, con lote constante.
- **E2:** tamaños `batch_size=1`, `5`, `15` y `30`, con misma inicialización.
- **E3:** dos semillas aleatorias distintas, mismo tamaño de lote.
- **E4:** tres puntos iniciales en el plano de $\phi$.

Registra: parámetros finales, pérdida final del **conjunto completo**, número de pasos y variabilidad visual. No compares solo la pérdida del último mini-batch.

## 6. Preguntas clave
¿Por qué la trayectoria es más ruidosa con subconjuntos pequeños? ¿Un mayor lote siempre produce mejor solución? ¿Por qué existe dependencia del inicio? ¿Qué significa que el gradiente de lote sea una estimación del gradiente completo?

## 7. Evidencias
Notebook ejecutado; tres comparaciones de curvas; tabla `alpha × batch_size`; interpretación de por qué una actualización puede aumentar la pérdida del conjunto completo.

---
**Fuente consultada:** estructura, celdas y consignas `TODO` del notebook oficial en la rama `main` (consulta realizada el 28/11/2026).
