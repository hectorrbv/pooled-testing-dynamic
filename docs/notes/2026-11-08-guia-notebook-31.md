# Guía del notebook 31 para explicárselo a Francisco

Para Héctor. Palabras simples, ecuaciones completas. Material: `augmented/notebooks/31_tasa_laminar.ipynb` y el borrador de Francisco del 3 de noviembre (§5.2 y C.1). Todos los números de esta guía están verificados con el código del repo.

## 0. La idea en una frase

Para cada $G$ calculamos la **mejor constante posible** del lado laminar en $q=\tfrac12$: un número $c^*(G)$ tal que toda política laminar acredita a lo sumo $c^*(G)$ sanos por prueba, y con muchas pruebas se llega a esa constante. Su cota $9/8$ vale para todo $G$; la nuestra es la exacta para cada $G$ y siempre queda abajo de $9/8$.

## 1. Las palabras

- **Átomo** $(m,r)$: un grupo de $m$ personas del que sabemos que hay $r$ infectadas, sin saber cuáles.
- **Bloque**: un grupo nuevo de a lo sumo $G$ personas que abrimos con una prueba y después exploramos con pruebas dentro de él.
- **Partir** un átomo: probar $k$ de sus $m$ personas. El conteo $X$ de esas $k$ sigue una hipergeométrica.
- **Abandonar** un átomo: no gastar más pruebas en él. Lo que ya se acreditó se queda.
- **Tasa** de un plan de bloque: $\mathbb E[\text{acreditados}]/\mathbb E[\text{pruebas}]$. Es un cociente de promedios.
- $c^*(G)$: la mejor tasa entre todos los planes de bloque con grupos de a lo sumo $G$.

## 2. Cómo se calcula $c^*(G)$

Le ponemos un **precio** $c$ a cada prueba. Para cada átomo calculamos lo que vale explorarlo bien, descontando $c$ por prueba:
$$W_c(m,r)=\max\Big\{\underbrace{m\cdot[r=0]}_{\text{parar}},\ \max_k\ \mathbb E\big[W_c(k,X)+W_c(m-k,\,r-X)\big]-c\Big\}.$$
Si el mejor bloque gana más de lo que cuesta, $c$ era bajo; si gana menos, era alto. La tasa es el precio donde gana justo cero:
$$c^*(G):\quad \max_{M\le G}\ \mathbb E\big[W_{c^*}(M,R)\big]=c^*,\qquad R\sim\mathrm{Bin}(M,\tfrac12).$$
El programa encuentra ese precio por iteración (Dinkelbach) con fracciones exactas hasta $G=20$.

## 3. Tres ejemplos a mano

**$G=2$: tasa $2/3$.** Probar un par.

| Conteo | Prob. | Qué pasa | Acreditados | Pruebas |
|---|---|---|---|---|
| 0 | 1/4 | los dos sanos | 2 | 1 |
| 1 | 1/2 | probar a uno resuelve a los dos | 1 | 2 |
| 2 | 1/4 | los dos infectados | 0 | 1 |

$\mathbb E[U]=\tfrac14\cdot2+\tfrac12\cdot1=1$, $\ \mathbb E[T]=\tfrac14+\tfrac12\cdot2+\tfrac14=\tfrac32$, tasa $=1/\tfrac32=\tfrac23$.

**$G=3$: tasa $9/13$.** Abrir un trío. Si el conteo es 2 o 3, abandonar. Si es 1, probar a una persona: con probabilidad $2/3$ está sana, y queda un par $(2,1)$ que se resuelve con una prueba más; con probabilidad $1/3$ es la infectada, y las otras dos quedan sanas. Desde el átomo $(3,1)$: acreditados $2$ siempre, pruebas $1+\tfrac23=\tfrac53$.
$$\mathbb E[U]=\tfrac18\cdot3+\tfrac38\cdot2=\tfrac98,\qquad \mathbb E[T]=1+\tfrac38\cdot\tfrac53=\tfrac{13}8,\qquad \text{tasa}=\tfrac{9}{13}.$$

**$G=4$: tasa $14/19$.** Abrir cuatro. Conteo 3 o 4: abandonar. Conteo 1: probar dos; siempre se acreditan 3 con 2 pruebas en total. Conteo 2: probar dos; con probabilidad $1/6$ salen 0 y con $1/6$ salen 2 (se acreditan 2 sin más pruebas); con $4/6$ sale 1 y quedan dos pares $(2,1)$, uno más de prueba para cada uno. Desde $(4,2)$: acreditados $2$, pruebas $1+\tfrac46\cdot2=\tfrac73$.
$$\mathbb E[U]=\tfrac1{16}\cdot4+\tfrac4{16}\cdot3+\tfrac6{16}\cdot2=\tfrac74,\qquad \mathbb E[T]=1+\tfrac4{16}\cdot2+\tfrac6{16}\cdot\tfrac73=\tfrac{19}8,\qquad \text{tasa}=\tfrac{14}{19}.$$

## 4. Por qué es una cota para toda política laminar

Es el mismo argumento de su C.1, con otro potencial.

- **Su versión.** $\Phi=\text{acreditados}+\sum_{\text{átomos sin resolver}}\psi(m,r)$, con $\psi=(m-2r)^2/m$. Abrir un grupo nuevo sube $\Phi$ a lo sumo $1$ en promedio. Partir sube a lo sumo $D(m,r,k)\le9/8$. Al sumar sobre $B$ pruebas: $V_{\rm lam}\le\tfrac98B$.
- **La nuestra.** El mismo $\Phi$ pero con $W_{c^*}$ en lugar de $\psi$. Por cómo se definió $W$, abrir un grupo nuevo sube $\Phi$ a lo sumo $c^*$ y partir también a lo sumo $c^*$. Además $W(m,0)=m$ y $W\ge0$, así que $\Phi$ domina lo acreditado. Al sumar: $V_{\rm lam}\le c^*(G)\,B$.
- **Por qué vale para cualquier política**, también las que alternan entre bloques: toda prueba laminar es abrir gente nueva o partir **un** átomo (forma normal). Cada prueba toca un solo sumando de $\Phi$, como en su C.1.
- **Por qué es la mejor cota de este tipo.** Repetir el mejor bloque con gente nueva logra $c^*(G)\,B-O(G)$. Ningún potencial por átomos puede dar una constante menor que $c^*(G)$.

**Dato útil para él.** Su tabla de C.1 ($\max_{r,k}D$ para $m=2,\dots,8$: $1,1,1,1,\tfrac{16}{15},\tfrac{37}{35},\tfrac{15}{14}$) la reprodujimos exacta. Como algunos pasos suben más de 1, **ningún argumento paso a paso con $\psi$ baja de 15/14**. Para llegar a 1 hace falta un potencial que "vea" varios pasos, y $W$ es ese potencial.

## 5. Por qué se alcanza, y por qué no con pocas pruebas

- **Se alcanza** repitiendo el mejor bloque con gente nueva: cada bloque es independiente de los demás. Por eso $V_{\rm lam}/B\to c^*(G)$ si $n\ge BG$.
- **Con pocas pruebas no**, porque el último bloque puede quedar a medias. Con $n=4$, $B=2$, $G=2$ el óptimo es $1.25$, no $\tfrac23\cdot2\approx1.33$.
- **Esto encaja con su ejemplo 6.7** ($n=3$, $B=2$, $G=3$, $q=3/5$): la regla de cociente abre el trío y logra $1.32$; el óptimo abre un par y logra $1.512$. Con presupuesto fijo, la regla de cociente no es óptima. Nuestra afirmación es solo sobre la tasa de largo plazo.

## 6. Cómo leer cada celda del notebook

1. **La tasa.** Curva azul: $c^*(G)$ de $G=1$ a $96$. Línea horizontal: su $9/8$. Punteada: el techo $\log_2(G+1)$. La azul sube despacio (0.778 en $G=8$, 0.869 en $G=96$) y nunca toca $9/8$.
2. **Segunda vía.** 18 óptimos laminares exactos ($G\le4$, $B\le12$, $n=BG$), divididos entre $B$. Suben hacia $c^*(G)$ y nunca la cruzan.
3. **La regla.** Para $G=8$, qué parte de cada átomo probar (número) o abandonar (×). Patrón: abandonar si más de la mitad está infectada; si no, probar una parte de alrededor de la mitad.
4. **General contra laminar.** Söderberg–Shapiro acredita $0.833$ por prueba con $G=7$; la tasa laminar es $0.768$. Ese diseño general le gana incluso a la tasa de largo plazo. La curva de Lindström es asintótica, de referencia.
5. **Otros $q$.** La tasa cambia mucho con $q$ (4.21 en $G=16$ con $q=0.9$). Es para después.
6. **El techo.** Por entropía, $V\le B\log_2(G+1)$ para cualquier política, sin "+1".

## 7. Qué está verificado y qué no

| Afirmación | Estado |
|---|---|
| Valores de $c^*(G)$, $G\le20$ | exactos (fracciones); $G>20$, punto flotante |
| $V_{\rm lam}\le c^*(G)B$ en 18 casos finitos y en la malla de 32 | verificado con el solver exacto por tipos |
| Bellman sobre perfiles en 6 casos pequeños | verificado (auditoría del 2-nov) |
| Su tabla de C.1 y $D\le9/8$ para $m\le40$ | reproducida exacta |
| $c^*(G)\le9/8$ | verificado para $G\le96$ |
| $V_{\rm lam}\le c^*(G)B$ para toda política laminar | derivación; falta la prueba escrita |
| $c^*(G)<1$ para todo $G$, y $c^*(G)\to1$ | conjetura |

## 8. Preguntas que puede hacer, y qué contestar

- **"¿Cubre políticas que alternan entre bloques?"** Sí: cada prueba toca un solo átomo, y el potencial es una suma por átomos. Es el mismo paso de su C.1.
- **"¿Y con presupuesto fijo?"** La cota $V\le c^*B$ vale para todo $B$. La igualdad es de largo plazo; con pocas pruebas se pierde el último bloque, como en su ejemplo 6.7.
- **"¿Converge a 1?"** No lo sabemos. Sube cada vez menos: $+0.034$ de $G=8$ a $16$, $+0.025$ de 16 a 32, $+0.021$ de 32 a 64. Si $c^*(G)<1$ para todo $G$, su $9/8$ mejora a $1$.
- **"¿Sirve con priors o utilidades distintos?"** No. Usa que dentro de un átomo todas las personas son iguales. Su §7 y G–H cubren lo heterogéneo con aproximaciones.
- **"¿Qué tan exacto es?"** Fracciones exactas hasta $G=20$; punto flotante después. Comprobado contra dos solvers independientes en casos pequeños.

## 9. Guion de cinco minutos

1. "En tu C.1 el potencial $(m-2r)^2/m$ sube a lo sumo $9/8$ por prueba. Reprodujimos tu tabla exacta: los máximos para $m\le8$ son $1,1,1,1,16/15,37/35,15/14$."
2. "Nos preguntamos cuál es la mejor constante posible. Si le ponemos precio $c$ a cada prueba, el valor de cada átomo $W_c(m,r)$ se calcula con una recursión. El precio donde el mejor bloque gana cero es $c^*(G)$."
3. "Con $W_{c^*}$ como potencial, tu mismo argumento da $V_{\rm lam}\le c^*(G)B$. Y repetir el mejor bloque lo alcanza. Entonces $c^*(G)$ es la constante exacta de largo plazo para cada $G$."
4. "Ejemplo: con $G=2$ es $2/3$. Probamos un par; si sale 1, probamos a uno: un sano cada 1.5 pruebas." (Si hay tiempo: $G=3$ da $9/13$.)
5. "Los números: 0.778 en $G=8$, 0.869 en $G=96$; siempre abajo de tu $9/8$. Creemos que nunca pasa de 1."
6. "Lo que no decimos: no es óptimo con presupuesto fijo, como muestra tu ejemplo 6.7; y no cubre priors distintos."
7. Pregunta: "¿Te interesa que escribamos esta constante exacta como refinamiento de tu §5.2, o prefieres que vayamos a la elección de raíces y la conjetura (77)?"

## 10. Qué no decir

- No "demostramos": el cálculo y las comprobaciones están; la prueba escrita falta.
- No "$c^*\to1$": es conjetura; los valores con $G>20$ son de punto flotante.
- No "la regla de cociente es óptima": lo es en tasa de largo plazo con $q$ homogéneo, no con presupuesto fijo.
- No presentar la línea de Lindström como diseños implementados.
