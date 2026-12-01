# Clase 4 — Optimización y descenso por gradiente

**Base bibliográfica:** Simon J. D. Prince, *Understanding Deep Learning*, capítulo 6. **Origen de notebooks:** repositorio oficial [`udlbook/udlbook`](https://github.com/udlbook/udlbook/tree/main/Notebooks/Chap06). Material complementario original en español; los notebooks del autor se mantienen sin modificaciones.

**Ruta didáctica común:** problema → función objetivo → símbolos → cálculo → predicción → ejecución → análisis de cambios → evidencias. Las celdas marcadas `TODO` deben completarse en una copia personal del notebook, no en el original del autor.

# Guía del notebook 6.4: Momentum y variante Nesterov

**Notebook oficial:** [6_4_Momentum.ipynb](https://github.com/udlbook/udlbook/blob/main/Notebooks/Chap06/6_4_Momentum.ipynb)  
**Abrir en Google Colab:** [6_4_Momentum.ipynb](https://colab.research.google.com/github/udlbook/udlbook/blob/main/Notebooks/Chap06/6_4_Momentum.ipynb)

## 1. Punto de partida
Se reutiliza el modelo **Gabor de 30 observaciones**. La primera parte ejecuta SGD sin inercia; la segunda añade momentum y la tercera una variante Nesterov. El notebook informa que, **en este caso**, Nesterov no mejora el resultado, lo cual es una observación del experimento y no una ley general.

## 2. Fórmula de momentum
Utilizando la convención del notebook, una posibilidad es

$$m_t=\beta m_{t-1}+g_t,\qquad\phi_{t+1}=\phi_t-\alpha m_t.$$

$m_t$ acumula direcciones anteriores; $\beta$ controla memoria (por ejemplo, 0.6 en el notebook), $g_t$ es gradiente del mini-batch y $\alpha$ controla el avance global.

La expresión $m_t=(1-\beta)m_{t-1}+\beta g_t$ **no es la misma parametrización**: compárala antes de copiar fórmulas de internet. La presentación utiliza la primera convención para su ejemplo docente.

## 3. Ejemplo numérico para comprender la inercia
Con $m_0=0$, $\beta=0.6$, $g_1=-2$, $g_2=-3$, $\alpha=0.1$ y $\phi_0=0$:

- $m_1=0.6(0)-2=-2$; $\phi_1=0-0.1(-2)=0.2$.
- $m_2=0.6(-2)-3=-4.2$; $\phi_2=0.2-0.1(-4.2)=0.62$.

La segunda actualización tiene mayor magnitud porque se acumulan gradientes compatibles.

## 4. Lectura de las celdas reales
1. Verifica la ejecución de SGD en el bloque inicial (semilla `np.random.seed(1)`, `batch_size=5`, `alpha=0.6`, `n_steps=81`).
2. En el bloque de momentum, identifica `beta=0.6`, la variable `momentum` inicializada a cero y el `TODO` que debe reemplazar `momentum = np.zeros([2,1])`.
3. Usa $m\leftarrow\beta m+g$ (con las dimensiones correctas) para completar el apartado, y compara la trayectoria con SGD.
4. En el apartado Nesterov, lee los `TODO` de `gradient` y `momentum`. Se evalúa el gradiente usando un punto anticipado; explica qué significa esa anticipación antes de programarla.
5. Mantén semilla, punto inicial y presupuesto de pasos constantes al comparar.

## 5. Experimentos
- **E1:** comparar `beta=0`, `0.3`, `0.6`, `0.9` sin cambiar otros parámetros.
- **E2:** elegir dos tasas de aprendizaje y observar estabilidad para cada beta.
- **E3:** comparar Nesterov y momentum clásico con pérdida final y trayectorias.

## 6. Interpretación y precauciones
Momentum no cambia la función de pérdida; modifica la regla de actualización. Los resultados dependen de la escala del gradiente, inicialización y número de pasos. Nesterov no tiene por qué superar momentum en toda función ni configuración.

**Entrega:** notebook con TODOS completados y al menos dos gráficos comparables; tabla con `beta`, método, pérdida final y explicación de las trayectorias.

---
**Fuente consultada:** estructura, celdas y consignas `TODO` del notebook oficial en la rama `main` (consulta realizada el 28/11/2026).
