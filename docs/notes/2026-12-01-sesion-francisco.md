# Sesión con Francisco (2026-12-01, martes; 63 min)

**Fuentes.** Fathom de la llamada ("Héctor BV" = micrófono del equipo, A y Héctor juntos; atribución por contenido). Sin guion congelado, sin WhatsApp la víspera. Acta redactada el 3-dic. De una sesión el 24-nov no hay registro.

**Entregado por el equipo:** nada escrito. Se llevó una duda de concepto (información y sucesos poco probables). No se hicieron las preguntas preparadas del arbitraje (Thm G.2, holgura del Lema 5.5, tasa $c^*(G)$, Lema 5.6 sin umbral, familia $10/9$).

## Resumen

Sesión de pizarrón. Francisco sigue "donde nos quedamos" [6:43]. El equipo pregunta por la relación entre "poco probable" e información; Francisco explica la entropía de Shannon como longitud promedio de una codificación y recorre, paso por paso, la prueba del Lema 5.5 del apéndice C.3. Cierra pidiendo pasar al Lema 5.6 y advierte que lo difícil viene después: el redondeo laminar.

## D1. Información y entropía [8:31–21:02]

- El equipo: una persona con probabilidad baja de estar sana es "costosa" de certificar; ¿cómo se relaciona con "mientras menos probable es algo, más información da"? [8:48–13:59]. Francisco matiza: "no necesariamente, depende también de la utilidad" [12:47]; acepta "es más costoso certificar como sano a alguien poco probable" [13:13].
- Su imagen: dos entidades y un canal; se conoce la distribución de los sucesos y hay que codificarlos con ceros y unos; al suceso muy probable se le da el nombre corto y los bits caros se reservan para la cola rara [13:59–17:06]. "La cantidad promedio de bits que mando es la entropía de Shannon… no puedes comprimir algo más allá de la entropía" [17:06–18:11].
- La distribución uniforme es la de mayor entropía: con un dado parejo de ocho caras hacen falta tres bits, y no hay codificación mejor [18:23–19:35]. Una distribución casi cierta "no tiene mucha información, porque ya sabes de antemano lo que va a ser" [19:35–20:15].
- "Para el contexto de esto vale la pena entender un poco las identidades que se utilizan… es todo un campo" [21:02].

## D2. La prueba del Lema 5.5, apéndice C.3, página 48 [22:19–1:00:16]

Duda del equipo: cómo la información sobre las personas queda limitada por el historial [22:19]. Recorrido de Francisco:

1. Ecuación (63): "la entropía siempre es menor o igual al logaritmo de los posibles resultados" [25:06].
2. $Z_i$ es el indicador de infección de la persona $i$ [26:39–27:37, 49:35].
3. La información mutua $I$: "qué tanto observar una te da información de la otra"; una de sus definiciones es la esperanza, sobre la segunda variable, de la divergencia KL entre la distribución condicionada y la previa [27:48–30:05, 54:15].
4. Dos distribuciones sobre el estado de $i$: la colapsada (sano con certeza) y la previa de Bernoulli. Su divergencia KL vale $\log_2(1/q_i)$; el término $0\log0$ se toma como cero [49:35–53:43].
5. Se condiciona en el suceso "el historial certifica a $i$", de probabilidad $c_i$, y se descarta el resto porque solo se quiere acotar por debajo: $I(Z_i;H)\ge c_i\log_2(1/q_i)$ [54:47–57:21]. "Este es el paso más difícil" [57:22].
6. Lo demás es subaditividad: la suma de las informaciones individuales no pasa de la entropía del transcript, acotada por $B\log_2(G+1)$; con $c_i=q_iy_i$ sale el lema [57:22–1:00:01].

"No me preocuparía tanto en entender muy profundamente la teoría de la información aquí, sino… ya sabemos de dónde proviene la expresión" [1:00:02]. "Ya me siento mucho más contento de esta expresión" [1:00:52].

## D3. Lo que sigue [1:00:16–1:02:24]

"Nos queda una todavía, la 5.6; al tenerla vamos a terminar de tener todas las maneras en que estamos acotando las $y$. Y de ahí sigue lo difícil: cómo, en diferentes regímenes, hacemos una asignación de pruebas laminar que obtiene gran parte de la utilidad de la óptima" [1:00:18]. "Yo diría que ya le metamos mano a la que sigue" [1:01:19]. "Si sacamos todo esto, está bien" [1:02:19].

## Contexto

Francisco: dos entregas grandes y calificaciones esta semana; su semestre termina en dos o tres semanas [0:48, 4:45]. El equipo: en Praga hasta el 31 de enero; viaje a España y Marruecos alrededor de Navidad [1:12–3:14]. El equipo atribuye la pérdida de ritmo a "las dos semanitas pasadas" [1:51].

## Lectura del soporte IA

- El recorrido de D2 es la prueba del manuscrito. La pieza de A, la prueba por rareza, llega al mismo lema sin información mutua ni KL; el paso 5 de Francisco es, en palabras de A, "un historial que certifica a $i$ pesa a lo sumo $q_i$".
- La imagen de la codificación responde la pregunta que A dejó el 10-nov (por qué 16 resultados son 4 bits): es el paso 6 del temario.
- Las cinco preguntas del arbitraje siguen sin hacerse.

## Compromisos

- **De Francisco:** mandar por WhatsApp la foto del pizarrón [1:01:19] · su dirección [4:45].
- **Del equipo:** Lema 5.6, comprobarlo (ítem de Fathom: Héctor) [1:01:18] · "echarle un ojo a lo demás".
- **Siguen:** el Lema 5.5 escrito por A; WhatsApp de estado; segunda vía y validación del Thm G.2 (Héctor); las preguntas del arbitraje.
