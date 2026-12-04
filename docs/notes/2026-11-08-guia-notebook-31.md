# Guía de estudio del notebook 31

Para Héctor. Para presentar a Francisco usa el notebook (cuatro celdas) y el guion de la sección 9. Esta guía es para estudiar: explica cada celda con palabras simples y ecuaciones completas. Todos los números están verificados con el código del repo (`augmented/notebooks/build_31_avances.py`).

## 0. La idea en una frase

Para cada $G$ calculamos la **mejor constante posible** del lado laminar con $q=\tfrac12$: un número $c^*(G)$ tal que ninguna política laminar acredita más de $c^*(G)$ sanos por prueba, y con muchas pruebas se llega a él. La cota $9/8$ del borrador vale para todo $G$; la nuestra es la exacta para cada $G$ y siempre queda abajo de $9/8$.

## 1. Las palabras

- **Átomo** $(m,r)$: un grupo de $m$ personas del que sabemos que hay $r$ infectadas, sin saber cuáles.
- **Bloque**: un grupo nuevo de a lo sumo $G$ personas que abrimos con una prueba y después exploramos con pruebas dentro de él.
- **Partir** un átomo: probar $k$ de sus $m$ personas. El conteo $X$ de esas $k$ sigue una hipergeométrica.
- **Abandonar** un átomo: no gastar más pruebas en él. Lo que ya se acreditó se queda.
- **Tasa** de un plan: $\mathbb E[\text{acreditados}]/\mathbb E[\text{pruebas}]$. Es un cociente de promedios.
- $c^*(G)$: la mejor tasa entre todos los planes de un bloque con grupos de a lo sumo $G$.

## 2. Celda 1, paso a paso

![](../../results/sesion_2026-11-10/notebook_31/tasa.png)

**Los ejes.** Horizontal: $G$, el tamaño máximo de grupo de una prueba (no es la población). Vertical: sanos acreditados por prueba, a la larga. Si una estrategia acredita 75 sanos con 100 pruebas, está en 0.75.

**La curva azul.** Cada punto es $c^*(G)$.

| $G$ | $c^*(G)$ | De dónde sale |
|---|---|---|
| 1 | 0.50 | uno por uno: cada prueba encuentra un sano con probabilidad ½ |
| 2 | 0.67 = 2/3 | un par; si sale 1 infectado, probar a uno |
| 3 | 0.69 = 9/13 | un trío; si sale 1, partirlo |
| 4 | 0.74 = 14/19 | cuatro; si salen 1 o 2, partir a la mitad |
| 8 | 0.78 | |
| 96 | 0.87 | punto flotante |

Sube rápido al principio y después casi no se mueve. Dar grupos más grandes a una política laminar casi no le ayuda.

**La línea café, $9/8$.** La cota del borrador: ninguna política laminar pasa de $1.125$. La azul nunca la toca, así que nuestro cálculo es consistente con su teorema. El hueco entre $0.87$ y $1.125$ dice que su cota es correcta pero no ajustada.

**La punteada, $\log_2(G+1)$.** El techo para **cualquier** política. Una prueba con $G$ personas tiene $G+1$ resultados posibles, así que da a lo sumo $\log_2(G+1)$ bits; con $q=\tfrac12$ acreditar a un sano cuesta un bit. Vale 1, 2, 3, 4, 5, 6 en $G=1,3,7,15,31,63$.

**Lo que dice la figura.** Lo laminar se queda abajo de 0.9; lo máximo concebible crece como $\log G$. El espacio entre las dos es lo que una política con grupos que se cruzan podría ganar. La celda 4 muestra que sí lo gana.

## 3. Cómo se calcula $c^*(G)$

Le ponemos un **precio** $c$ a cada prueba. Para cada átomo calculamos lo que vale explorarlo bien, descontando $c$ por prueba:
$$W_c(m,r)=\max\Big\{m\cdot[r=0],\ \ \max_k\ \mathbb E\big[W_c(k,X)+W_c(m-k,\,r-X)\big]-c\Big\}.$$
El primer término es parar; el segundo, partir con la mejor $k$. Si el mejor bloque gana más de lo que cuesta, $c$ era bajo; si gana menos, era alto. La tasa es el precio donde gana justo cero:
$$\max_{M\le G}\ \mathbb E\big[W_{c^*}(M,R)\big]=c^*,\qquad R\sim\mathrm{Bin}(M,\tfrac12).$$
El programa encuentra ese precio por iteración, con fracciones exactas hasta $G=20$.

## 4. Tres ejemplos a mano

**$G=2$: tasa $2/3$.** Probar un par.

| Conteo | Prob. | Qué pasa | Acreditados | Pruebas |
|---|---|---|---|---|
| 0 | 1/4 | los dos sanos | 2 | 1 |
| 1 | 1/2 | probar a uno resuelve a los dos | 1 | 2 |
| 2 | 1/4 | los dos infectados | 0 | 1 |

$\mathbb E[U]=1$, $\ \mathbb E[T]=\tfrac32$, tasa $=\tfrac23$.

**$G=3$: tasa $9/13$.** Abrir un trío; con conteo 2 o 3, abandonar. Con conteo 1, probar a una persona: con probabilidad $2/3$ está sana y queda un par $(2,1)$, que se resuelve con una prueba más; con $1/3$ es la infectada y las otras dos quedan sanas. Desde $(3,1)$: 2 acreditados con $\tfrac53$ pruebas.
$$\mathbb E[U]=\tfrac18\cdot3+\tfrac38\cdot2=\tfrac98,\qquad \mathbb E[T]=1+\tfrac38\cdot\tfrac53=\tfrac{13}8,\qquad \text{tasa}=\tfrac{9}{13}.$$

**$G=4$: tasa $14/19$.** Abrir cuatro; con conteo 3 o 4, abandonar. Con conteo 1, probar dos: siempre 3 acreditados con 2 pruebas. Con conteo 2, probar dos: con $\tfrac26$ se resuelve todo; con $\tfrac46$ quedan dos pares $(2,1)$, una prueba más para cada uno.
$$\mathbb E[U]=\tfrac1{16}\cdot4+\tfrac4{16}\cdot3+\tfrac6{16}\cdot2=\tfrac74,\qquad \mathbb E[T]=1+\tfrac4{16}\cdot2+\tfrac6{16}\cdot\tfrac73=\tfrac{19}8,\qquad \text{tasa}=\tfrac{14}{19}.$$

## 5. Celda 2: por qué es una cota para toda política laminar

Es el mismo argumento de C.1 del borrador, con otro potencial.

- **El del borrador.** $\Phi=\text{acreditados}+\sum_{\text{átomos sin resolver}}\psi(m,r)$, con $\psi=(m-2r)^2/m$. Abrir un grupo nuevo sube $\Phi$ a lo sumo $1$ en promedio; partir, a lo sumo $D(m,r,k)\le9/8$. Al sumar sobre $B$ pruebas: $V_{\rm lam}\le\tfrac98B$.
- **El nuestro.** El mismo $\Phi$ con $W_{c^*}$ en lugar de $\psi$. Por cómo se definió $W$, abrir un grupo nuevo sube $\Phi$ a lo sumo $c^*$ y partir también. Como $W(m,0)=m$ y $W\ge0$, $\Phi$ domina lo acreditado. Al sumar: $V_{\rm lam}\le c^*(G)\,B$.
- **Vale para cualquier política**, también las que alternan entre bloques: toda prueba laminar es abrir gente nueva o partir **un** átomo. Cada prueba toca un solo sumando de $\Phi$.
- **Es la mejor cota de este tipo.** Repetir el mejor bloque logra $c^*(G)B-O(G)$. Ningún potencial por átomos da una constante menor.

**El dato de la tabla.** Los máximos de $D$ en C.1 para $m=2,\dots,8$ son $1,1,1,1,\tfrac{16}{15},\tfrac{37}{35},\tfrac{15}{14}$; los reprodujimos exactos. Como algunos pasos suben más de 1, ningún argumento paso a paso con $\psi$ baja de $15/14$. Para llegar a 1 hace falta un potencial que vea varios pasos, y $W$ es ese potencial.

## 6. Celda 3: con pocas pruebas se obtiene algo menos

![](../../results/sesion_2026-11-10/notebook_31/segunda_via.png)

Cada línea es un $G$; cada punto, el óptimo laminar exacto con $B$ pruebas y $n=BG$ personas, dividido entre $B$. Suben hacia su línea punteada $c^*(G)$ y nunca la cruzan. La razón de que queden abajo: con pocas pruebas, el último bloque puede quedar a medias. Con $n=4$, $B=2$, $G=2$ el óptimo es $1.25$, no $\tfrac23\cdot2\approx1.33$.

Esto encaja con el ejemplo 6.7 del borrador ($n=3$, $B=2$, $G=3$, $q=3/5$): la regla de cociente abre el trío y logra $1.32$; el óptimo abre un par y logra $1.512$. Con presupuesto fijo, la regla de cociente no es óptima. Lo nuestro es sobre la tasa de largo plazo.

## 7. Celda 4: la ventaja del general crece con $G$

![](../../results/sesion_2026-11-10/notebook_31/general.png)

**La familia de Lindström** (ecuación (32) del borrador): con $B_k=2^k-1$ pruebas se identifica a $n_k=k\,2^{k-1}$ personas. Identificar a todos acredita $n_k/2$ sanos, así que la tasa del general es $n_k/(2B_k)$. Cada grupo tiene a lo sumo $n_k$ personas, así que basta $G=n_k$.

| $k$ | personas $n_k$ | pruebas $B_k$ | general por prueba | laminar $c^*(n_k)$ | general / laminar |
|---|---|---|---|---|---|
| 2 | 4 | 3 | 0.667 | 0.737 | 0.91 |
| 3 | 12 | 7 | 0.857 | 0.799 | 1.07 |
| 4 | 32 | 15 | 1.067 | 0.838 | 1.27 |
| 5 | 80 | 31 | 1.290 | 0.865 | 1.49 |

La ventaja crece cerca de 0.2 por cada paso de $k$, es decir, como $\log G$. Es la separación de Francisco con números. Dos precisiones:

- Usar $G=n_k$ es conservador: las filas pueden tener menos personas, y entonces la constante laminar de comparación sería todavía menor.
- Para $k\ge3$ usamos el teorema de Lindström como está citado en el borrador; no construimos esas matrices. Verificados por enumeración están el detector de 4 ($k=2$) y Söderberg–Shapiro (0.833 contra 0.768 con $G=7$).

## 8. Lo que quedó fuera del notebook

**La regla óptima** ($G=8$): cada casilla dice cuántas personas del átomo probar; × es abandonar.

![](../../results/sesion_2026-11-10/notebook_31/regla.png)

Abandonar un átomo si más de la mitad está infectada (exacto); si no, probar una parte de alrededor de la mitad (con varios empates exactos).

**Otros $q$.** La tasa se calcula igual. Con $q=0.9$: 4.21 en $G=16$ y 4.81 en $G=48$. En todos los $q$ la curva se aplana; cambia el nivel. El techo de información no decide si $q=\tfrac12$ es el peor caso.

**El techo sin "+1".** Un historial $h$ que acredita $m(h)$ sanos tiene probabilidad a lo sumo $2^{-m(h)}$, así que $m(h)\le\log_2(1/P(h))$. Al promediar, $\mathbb E[m]\le H(\text{historial})\le B\log_2(G+1)$.

## 9. Guion de tres minutos (una idea por celda)

1. **Celda 1.** "Para cada $G$ calculamos la mejor constante laminar: $2/3$ con pares, $0.78$ con $G=8$, $0.87$ con $G=96$. Siempre bajo tu $9/8$, mientras el techo crece como $\log G$."
2. **Celda 2.** "Es tu argumento de C.1 con otro potencial: el valor de seguir explorando cada átomo si cada prueba cuesta $c^*$. Reprodujimos tu tabla de C.1 exacta."
3. **Celda 3.** "Con pocas pruebas se obtiene algo menos, porque el último bloque queda a medias. Por eso hablamos de tasa de largo plazo, como en tu ejemplo 6.7."
4. **Celda 4.** "Con tu familia de Lindström, el general gana 1.07, 1.27 y 1.49 veces con $k=3,4,5$. La ventaja crece como $\log G$."
5. **Pregunta.** "¿Te sirve esta constante exacta como refinamiento de tu §5.2, o prefieres que vayamos a la elección de raíces y la conjetura (77)?"

## 10. Preguntas probables, y qué contestar

- **"¿Cubre políticas que alternan entre bloques?"** Sí: cada prueba toca un solo átomo y el potencial es una suma por átomos, como en C.1.
- **"¿Y con presupuesto fijo?"** $V\le c^*B$ vale para todo $B$; la igualdad es de largo plazo.
- **"¿Converge a 1?"** No lo sabemos. Sube cada vez menos: $+0.034$ de $G=8$ a 16, $+0.025$ de 16 a 32, $+0.021$ de 32 a 64. Si $c^*(G)<1$ para todo $G$, su $9/8$ mejora a $1$.
- **"¿Sirve con priors o utilidades distintos?"** No: usa que dentro de un átomo todos son iguales. Su §7 y G–H cubren lo heterogéneo.
- **"¿Por qué $G=n_k$ en Lindström?"** Porque ningún grupo tiene más de $n_k$ personas. Es conservador.

## 11. Qué está verificado y qué no

| Afirmación | Estado |
|---|---|
| $c^*(G)$ para $G\le20$ | exacto (fracciones); $G>20$, punto flotante |
| $V_{\rm lam}\le c^*(G)B$ en 18 casos finitos y en la malla de 32 | verificado con el solver exacto |
| Tabla de C.1 y $c^*(G)\le9/8$ | reproducida exacta; verificado hasta $G=96$ |
| Detector de 4 y Söderberg–Shapiro identifican a todos | verificado por enumeración |
| Lindström con $k\ge3$ | teorema citado en el borrador; no construido |
| $V_{\rm lam}\le c^*(G)B$ para toda política laminar | derivación; falta la prueba escrita |
| $c^*(G)<1$ y $c^*(G)\to1$ | conjetura |

## 12. Qué no decir

- No "demostramos": el cálculo y las comprobaciones están; la prueba escrita falta.
- No "$c^*\to1$": es conjetura.
- No "la regla de cociente es óptima": lo es en tasa de largo plazo, con $q$ homogéneo.
- No "construimos Lindström": usamos su teorema para $k\ge3$.
