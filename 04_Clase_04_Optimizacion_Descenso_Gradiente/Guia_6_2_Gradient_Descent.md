# Clase 4 — Optimización y descenso por gradiente

**Base bibliográfica:** Simon J. D. Prince, *Understanding Deep Learning*, capítulo 6. **Origen de notebooks:** repositorio oficial [`udlbook/udlbook`](https://github.com/udlbook/udlbook/tree/main/Notebooks/Chap06). Material complementario original en español; los notebooks del autor se mantienen sin modificaciones.

**Ruta didáctica común:** problema → función objetivo → símbolos → cálculo → predicción → ejecución → análisis de cambios → evidencias. Las celdas marcadas `TODO` deben completarse en una copia personal del notebook, no en el original del autor.

# Guía del notebook 6.2: Descenso por gradiente en regresión lineal

**Notebook oficial:** [6_2_Gradient_Descent.ipynb](https://github.com/udlbook/udlbook/blob/main/Notebooks/Chap06/6_2_Gradient_Descent.ipynb)  
**Abrir en Google Colab:** [6_2_Gradient_Descent.ipynb](https://colab.research.google.com/github/udlbook/udlbook/blob/main/Notebooks/Chap06/6_2_Gradient_Descent.ipynb)

## 1. Planteamiento y arquitectura del modelo
El notebook usa **12 pares** $(x_i,y_i)$ y una recta $\hat y_i=\phi_0+\phi_1x_i$. Se desean encontrar intercepto $\phi_0$ y pendiente $\phi_1$ que acerquen la recta a las observaciones.

## 2. Pérdida y derivación completa
El código pide la **suma** de cuadrados, no el MSE:

$$L(\phi_0,\phi_1)=\sum_{i=1}^{N}(\phi_0+\phi_1x_i-y_i)^2.$$

Para cada término, aplicamos regla de la cadena a $r_i=\phi_0+\phi_1x_i-y_i$:

$$\frac{\partial L}{\partial\phi_0}=\sum_i2r_i\cdot1=2\sum_i(\hat y_i-y_i),$$
$$\frac{\partial L}{\partial\phi_1}=\sum_i2r_i\cdot x_i=2\sum_i(\hat y_i-y_i)x_i.$$

**Interpretación:** $\partial L/\partial\phi_0$ mide sensibilidad al desplazar la recta; $\partial L/\partial\phi_1$ mide sensibilidad al cambiar su inclinación. Si usamos MSE, las derivadas anteriores se dividen entre $N$.

La actualización es $\boldsymbol\phi_{t+1}=\boldsymbol\phi_t-\alpha_t\nabla L(\boldsymbol\phi_t)$, con búsqueda lineal interna para elegir $\alpha_t$.

## 3. Ejemplo manual previo a Python
Con dos pares $(0,1)$ y $(1,3)$, y $\boldsymbol\phi=(0,0)$:

- Predicciones $(0,0)$; residuos predicción − real: $(-1,-3)$.
- $L=1+9=10$.
- $\partial L/\partial\phi_0=2(-1-3)=-8$.
- $\partial L/\partial\phi_1=2[(-1)0+(-3)1]=-6$.
- Si $\alpha=0.1$, $\boldsymbol\phi^+=(0.8,0.6)$.
- Nuevas predicciones: $(0.8,1.4)$; nueva SSE $=0.04+2.56=2.60$.

Comprueba por qué $L$ se redujo en ese paso, sin suponer que ocurre con cualquier $\alpha$.

## 4. Recorrido exacto del notebook
1. Examina `data` de forma $(2,12)$ y `model(phi,x)`; identifica parámetro intercepto y pendiente.
2. Ejecuta `draw_model` para la inicialización $\phi_0=0.6,\phi_1=-0.2$ y registra qué tan lejos está la recta de los puntos.
3. Completa `compute_loss(data_x,data_y,model,phi)` y comprueba la referencia numérica mostrada por el notebook: aproximadamente **12.367** para sus parámetros de control.
4. Ejecuta `draw_loss_function` para interpretar el paisaje de pérdida en dos dimensiones.
5. Completa `compute_gradient` usando las dos derivadas anteriores.
6. Compara los resultados con las **diferencias finitas** que el notebook calcula con `delta=0.0001`:

$$\frac{\partial L}{\partial\phi_j}\approx\frac{L(\boldsymbol\phi+\delta\mathbf e_j)-L(\boldsymbol\phi)}{\delta}.$$

7. Revisa la función de búsqueda lineal incorporada y completa `gradient_descent_step` según la secuencia gradiente → búsqueda de $\alpha$ → actualización.
8. Ejecuta 10 pasos desde la inicialización del notebook, guarda la curva final y la trayectoria en el plano de parámetros.

## 5. Experimentos y productos
**Experimento A:** antes y después: anota $\phi_0,\phi_1,L$. **B:** modifica ambos parámetros iniciales y compara trayectorias. **C:** contrasta gradiente analítico y diferencias finitas; informa error absoluto. **D:** explica por qué usar MSE en lugar de SSE sin adaptar $\alpha$ cambia las magnitudes de actualización.

**Entrega:** notebook personal con celdas completadas, tabla de 5–10 iteraciones, dos capturas de figura y explicación final sobre convergencia.

## 6. Errores frecuentes
Confundir la disposición de `data[0,:]` (entradas) y `data[1,:]` (salidas); olvidar el factor 2; confundir gradiente de SSE con MSE; no respetar dimensiones de `phi` y gradientes; devolver `phi` sin actualizar.

---
**Fuente consultada:** estructura, celdas y consignas `TODO` del notebook oficial en la rama `main` (consulta realizada el 28/11/2026).
