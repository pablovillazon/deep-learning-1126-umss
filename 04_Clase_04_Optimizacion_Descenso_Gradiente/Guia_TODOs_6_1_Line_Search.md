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

# Guía resuelta 6.1 — Line Search

> **Guía de apoyo con soluciones consultables.** Lee el enunciado original, intenta resolverlo durante 5–10 minutos, compara con la pista y solo entonces consulta la **solución exacta para reemplazar el TODO**. Las respuestas son propuestas didácticas originales compatibles con el código revisado; **no son una transcripción de un solucionario oficial**.

**Cómo usarla:** abre el notebook original desde el enlace, ejecútalo en orden, busca la **celda indicada (contada desde 0)**, sustituye únicamente las líneas señaladas por el código propuesto, vuelve a ejecutar y escribe tu interpretación. Las celdas de texto de introducción que mencionan `TODO` no requieren reemplazo.


**Notebook oficial:** [6_1_Line_Search.ipynb](https://github.com/udlbook/udlbook/blob/main/Notebooks/Chap06/6_1_Line_Search.ipynb). **Objetivo:** reducir un intervalo de búsqueda para encontrar un mínimo de una función en una dimensión. Se usa un esquema de cuatro puntos ordenados $a<b<c<d$.

## Fundamento y lectura de variables

Se evalúan $L(a)$, $L(b)$, $L(c)$ y $L(d)$. Las reglas de actualización reducen el intervalo donde esperamos encontrar el mínimo. Se termina cuando los puntos interiores están próximos o se alcanza `max_iter`.

### TODO 1 — Regla 1; celda 6

**Ubicación:** sustituir el bloque `if (0): continue` que aparece bajo `Rule #1`.

**Pista:** si $L(a)$ es el menor de los cuatro, acercar los otros tres puntos a $a$ a la mitad de su distancia previa.

```python
if np.argmin((lossa, lossb, lossc, lossd)) == 0:
    b = a + (b - a) / 2.0
    c = a + (c - a) / 2.0
    d = a + (d - a) / 2.0
    continue
```

**Interpretación:** se conserva el extremo izquierdo y se estrecha el intervalo a su alrededor. No confundir comparar alturas con comparar coordenadas.

### TODO 2 — Regla 2; celda 6

**Ubicación:** segundo bloque `if (0): continue`.

**Pista:** si $L(b)<L(c)$, descartar la parte derecha: el antiguo $c$ se convierte en el nuevo $d$.

```python
if lossb < lossc:
    d = c
    b = a + (d - a) / 3.0
    c = a + 2.0 * (d - a) / 3.0
    continue
```

### TODO 3 — Regla 3; celda 6

**Ubicación:** tercer bloque `if(0): continue`.

**Pista:** si no se activaron las reglas anteriores, desplazarse hacia la derecha utilizando el antiguo $b$ como extremo izquierdo.

```python
if lossc <= lossb:
    a = b
    b = a + (d - a) / 3.0
    c = a + 2.0 * (d - a) / 3.0
    continue
```

**Nota:** en caso de igualdad se adopta la rama derecha; el código de referencia usa una rama por defecto equivalente. La solución es una regla heurística; no garantiza un mínimo global en funciones multimodales.

### TODO 4 — Valor final; celda 6

**Ubicación:** reemplazar `soln = 1`.

```python
soln = (b + c) / 2.0
```

**Razón:** el punto medio de los dos puntos interiores representa el intervalo reducido. Comprueba que el resultado permanece en `[0,1]`.

## Verificación y actividad

Ejecuta la **celda 7**. La gráfica debe mostrar intervalos progresivamente más estrechos y una posición final de pérdida menor que la inicial. Cambia `max_iter` entre 2, 10 y 20; compara anchura final y evaluación de la pérdida. Si la función tiene varios mínimos locales, una búsqueda local no garantiza hallar el mejor mínimo global.
