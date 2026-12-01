# Clase 4 — Optimización y descenso por gradiente

**Base bibliográfica:** Simon J. D. Prince, *Understanding Deep Learning*, capítulo 6. **Origen de notebooks:** repositorio oficial [`udlbook/udlbook`](https://github.com/udlbook/udlbook/tree/main/Notebooks/Chap06). Material complementario original en español; los notebooks del autor se mantienen sin modificaciones.

**Ruta didáctica común:** problema → función objetivo → símbolos → cálculo → predicción → ejecución → análisis de cambios → evidencias. Las celdas marcadas `TODO` deben completarse en una copia personal del notebook, no en el original del autor.

# Guía del notebook 6.1: Búsqueda lineal y acotación

**Notebook oficial:** [6_1_Line_Search.ipynb](https://github.com/udlbook/udlbook/blob/main/Notebooks/Chap06/6_1_Line_Search.ipynb)  
**Abrir en Google Colab:** [6_1_Line_Search.ipynb](https://colab.research.google.com/github/udlbook/udlbook/blob/main/Notebooks/Chap06/6_1_Line_Search.ipynb)

## 1. ¿Qué problema resuelve?
Se busca reducir una función de pérdida escalar $L(\phi)$ en el intervalo $[0,1]$ usando evaluaciones sucesivas. Este notebook investiga la **búsqueda en una dimensión** y utiliza cuatro puntos $a<b<c<d$ para decidir cómo estrechar el intervalo.

La función que el notebook define es:

$$L(\phi)=1-0.5\exp[-(\phi-0.65)^2/0.1]-0.45\exp[-(\phi-0.35)^2/0.02].$$

Es una función ilustrativa con diferentes depresiones, no un entrenamiento de red real. **No presupongas que la búsqueda devuelve un mínimo global:** en paisajes multimodales el resultado puede depender del intervalo y de las reglas.

## 2. Fundamentación matemática
Una búsqueda lineal típica asociada a GD estudia $F(\alpha)=L(\phi-\alpha g)$ para una dirección $g$. En este notebook se investiga directamente la minimización de una función escalar; conecta ambas ideas, pero no son el mismo problema en todas las celdas.

La condición de parada del código es $|b-c|\le\mathrm{thresh}$ o alcanzar `max_iter`. El gráfico marca los puntos candidatos y permite ver cuáles regiones permanecen en la búsqueda.

## 3. Guía paso a paso sobre las celdas reales
1. Ejecuta importaciones, definición de `loss_function(phi)` y `draw_function`.
2. Observa que las celdas muestran una curva con dos regiones de pérdida baja. Predice visualmente dónde podría estar el mínimo global.
3. Localiza `line_search(loss_function, thresh=.0001, max_iter=10, draw_flag=False)` y lee la inicialización `a=0`, `b=0.33`, `c=0.66`, `d=1.0`.
4. Completa las reglas indicadas por `TODO` dentro del `while` (decisiones sobre qué puntos conservar y recalcular).
5. Activa `draw_flag=True`. Relaciona las impresiones `a,b,c,d` con las regiones coloreadas de cada figura.
6. Experimenta con `thresh` y `max_iter`, un parámetro cada vez, sin confundir tolerancia con tamaño de paso GD.

## 4. Ejemplo de verificación manual
Evalúa la función en $\phi=0.35$ y $\phi=0.65$, sin concluir que esos puntos sean mínimos exactos. Aproximadamente:

- $L(0.35)=1-0.5e^{-0.9}-0.45\approx0.3467$.
- $L(0.65)=1-0.5-0.45e^{-4.5}\approx0.4950$.

El valor más bajo entre **esos dos puntos** es el de $0.35$; ello no sustituye una búsqueda completa del mínimo.

## 5. Actividades del estudiante
**A.** Completa todos los `TODO` del algoritmo y documenta cada regla en una frase. **B.** Guarda una tabla de cuatro iteraciones con $a,b,c,d$ y valores $L(a)$...$L(d)$. **C.** Contrasta una ejecución con `max_iter=5` y otra con `max_iter=20`. **D.** Explica cuándo una búsqueda local en intervalos puede fallar al identificar el mínimo global.

**Evidencia:** archivo ejecutado, captura o tabla de intervalos, valor final y justificación de la condición de parada.

## 6. Preguntas de interpretación
- ¿Por qué el algoritmo necesita evaluar más de un punto?
- ¿Qué cambia al variar la tolerancia de parada?
- ¿Encontrar un valor bajo en un intervalo demuestra que sea el menor valor posible en todo el dominio?

## 7. Errores frecuentes
No igualar `thresh` con el *learning rate*. No presentar el método como optimización global garantizada. No cambiar varias reglas a la vez antes de comprobar cómo funciona cada una.

---
**Fuente consultada:** estructura, celdas y consignas `TODO` del notebook oficial en la rama `main` (consulta realizada el 28/11/2026).
