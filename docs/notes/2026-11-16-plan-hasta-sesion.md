# Plan hasta la sesión — lun 16-nov → mar 24-nov, 19:00 Praga (por confirmar con Francisco) — semana 1 del relanzamiento

**Autocontenido para Héctor.** Supersede a `2026-10-30-plan-hasta-sesion.md`. Fuentes: acta del 10-nov (`2026-11-10-sesion-francisco.md`), relanzamiento (`2026-11-16-relanzamiento.md`), mapa de verificación (`2026-11-13-verificacion-manuscrito.md`), plan maestro §1 y §34-bis. **La sesión del 17-nov se canceló**; la próxima es el martes 24-nov. **A arranca el martes 17 a primera hora** (aviso del lunes 16 por la noche): el calendario de abajo ya está corrido un día y el colchón del domingo queda consumido. **Horas declaradas por A (16-nov):** 2 h diarias; los fines de semana, quizá más. **Héctor:** ≈ 2–3 h/día (por confirmar). **Regla:** una pieza escrita por persona, enviada la víspera; nada de §6–§8 esta semana.

**Ajuste del dom 29-nov.** La semana del 16-nov pasó sin horas registradas de A, y nada de este plan se subió al remoto: Héctor no lo ha recibido. De la sesión del 24-nov no hay registro. **Próxima sesión: martes 1-dic, 19:00 Praga (por confirmar).** A retoma hoy y pide progreso honesto, sin prisa. Las piezas y el reparto de abajo siguen vigentes; cambian las fechas:

| Día | A | Héctor (desde que reciba el push) |
|---|---|---|
| dom 29 | Paso 4: rareza con monedas distintas | — |
| lun 30 | Paso 5: el puntaje de un historial; paso 6 si fluye. **WhatsApp de estado a Francisco antes de 20:00**, en sus palabras: qué está cerrado, qué sigue, confirmación de la sesión | Segunda vía de la tabla de deriva (1 h); validación del contraejemplo del Thm G.2 (45 min) |
| mar 1-dic | Guion honesto congelado a las 16:00: pasos cerrados, lo que falta, preguntas (41) y (42); sesión 19:00 | Lo que haya cerrado, con su etiqueta; notebook 31 en tres minutos |

El lema escrito (pieza 1) y su PDF pasan a la víspera de la sesión siguiente. El calendario día por día de §3 queda como referencia de orden, no de fechas.

## 0. Qué pasó el 10-nov y qué cambia

- Francisco presentó el manuscrito de 67 páginas del Overleaf (generado con asistencia de IA). **Encargo:** entender y verificar por pedazos **§5.4 en adelante**; después reescribirlo y declarar el uso de IA; experimentos con gráficas en paralelo.
- §5.4 son **tres restricciones** sobre $y_i=c_i/q_i$ (con $c_i$ la probabilidad de que $i$ quede certificado), válidas para toda política, con o sin cruces:

$$\sum_i y_i\le BG,\qquad \sum_i q_i\,y_i\log_2\frac1{q_i}\le B\log_2(G+1),\qquad \sum_{i:\,q_i\le1/2}y_i\le2\,(2^B-1).$$

- §5.5 las **redondea** a políticas laminares: sanos probables ($q_i>\tfrac12$) a botes estáticos; infectados probables ($q_i\le\tfrac12$) a proyectos de búsqueda ordenados por utilidad. Resultado enunciado: $AUG<219\,(1+\lceil\log_2G\rceil)\,LAM$.
- **Reparto de la verificación:** A lleva el Lema 5.5 (es su lema de información) y el 5.4; Héctor lleva el 5.6, el redondeo de infectados probables y los experimentos. El redondeo de sanos probables es de A la semana 2.
- El notebook 31 no se presentó el 10-nov. Va el 24-nov en tres minutos: tu $c^*(G)$ queda debajo del $9/8$ del Thm 5.3.
- **Arbitraje del soporte IA (13-nov, diagnóstico):** seis lecturas independientes del manuscrito con código propio. Ningún enunciado falso ni número incorrecto; §5 resiste entero; **un error de prueba en el Thm G.2** (prior común, $q\le\tfrac12$); correcciones y constantes mejorables en el mapa de verificación. Tu $c^*(G)$ fue recalculada desde cero y coincide con tu tabla hasta $G=96$. Scripts: `augmented/arbitraje_ia_2026-11-13/` y `augmented/verificacion_manuscrito_s5.py`. **Es código del soporte IA: no sube de diagnóstico hasta tu segunda vía.**
- **Aviso para tu LP:** HiGHS con objetivos sin escalar del orden de $10^{-13}$ devolvió soluciones no óptimas; normaliza el objetivo.

## 1. Piezas de la semana

| # | Pieza | Dueño | Estado hoy | Etiqueta el martes 24 |
|---|---|---|---|---|
| 1 | **Lema 5.5** con prueba elemental por rareza, una página; **WhatsApp lun 23 antes de 20:00** | A (prueba), IA (typeset), Héctor (árbitro) | pasos 1–3 cerrados (`augmented/paper/lema_5_5_construccion.md`); faltan los pasos 4–8 | verificada si cierran los seis puntos; si no, "en escritura" |
| 2 | Lema 5.4 (exposición), media página | A | argumento conocido desde el 6-oct | en palabras de A |
| 3 | WhatsApp a Francisco con las ideas anunciadas el 10-nov y la confirmación del 24-nov; **jue 19 antes de 20:00** | A | no escrito; quedó debiendo de la semana pasada | enviado |
| 4 | **Lema 5.6** (firmas de incidencia), una página, con enumeración exhaustiva en un caso chico | Héctor | sin abrir | en palabras de Héctor |
| 5 | Segunda vía del script del soporte IA: deriva con descarte de hijos todo-infectados; las tres restricciones | Héctor | el script corrió el 13-nov | validado u objetado |
| 6 | LP de certificación (ec. 51) contra $AUG$ y $LAM$ exactos | Héctor | sin abrir | tabla y figura |
| 7 | Mapa de verificación al día | IA redacta; A y Héctor firman sus filas | arbitraje del 13-nov | filas 5.4–5.6 firmadas u objetadas |
| 8 | Guion del 24-nov (`docs/notes/2026-11-24-guion-sesion.md`) | A y Héctor; IA arma | — | congelado 16:00 |
| 9 | **Hallazgo del arbitraje: error en la prueba del Thm G.2 con $q\le\tfrac12$.** Validar el contraejemplo ($B=16$, $G=2^{12}$, $q=2^{-32}$: la cota de la prueba vale $q\cdot65536$; el coeficiente de salud rara del Thm 4.6 da $q\cdot20479$) | Héctor | hallazgo del soporte IA | validado o refutado, diez líneas |

## 2. Arranque (mar 17)

**A (2 h).** Paso 4 del temario: rareza con monedas distintas, con la tabla del chat ($q=(0.9,0.5,0.2)$); está también en `augmented/paper/lema_5_5_construccion.md` §5. Si cierra, arranque del paso 5.

**Héctor.**
1. `git pull` en `augmented/correctness-and-paper`: acta, relanzamiento, este plan, el mapa, el arbitraje y el script.
2. *Programa (1 h).* Corre `python3 augmented/verificacion_manuscrito_s5.py` y léelo. Después repite la parte (1) con tu propio código del notebook 30: a la identidad $4r(m-r)/(m(m-1))$ réstale los hijos todo-infectados y confirma la tabla de C.1 ($m\le8$: $1,1,1,1,16/15,37/35,15/14$) y el máximo $499/462$ en $(11,5,5)$. Veredicto en una fila de `results/sesion_2026-11-24/segunda_via_s5.md`.
3. *Teoría (1 h).* Lee §5.4 y C.4 del manuscrito (el PDF lo tienes del Overleaf). Escribe, con tus palabras, qué es la **firma de incidencia** de una persona y por qué dos personas con la misma firma, con los estados intercambiados, producen el mismo transcript.

## 3. Día por día

| Día | A (2 h; fin de semana, más) | Héctor, programa (primero) | Héctor, teoría (resto) |
|---|---|---|---|
| **lun 16** | — (A arranca el martes) | — (el plan llega con el push) | — |
| **mar 17** | §2 | §2 | §2 |
| **mié 18** | Paso 5: el puntaje de un historial; cada historial aporta a lo sumo 1; el puntaje promedio no pasa de $K$. | Enumeración exhaustiva propia de las tres restricciones en $n=3$, $B=2$ (todas las políticas adaptativas). | **Lema 5.6, parte 1:** la inyección (voltear a la persona de sana a infectada) y por qué es inyectiva. |
| **jue 19** | Paso 6: bits; certificar a $i$ cuesta $\log_2(1/q_i)$ bits; por qué 16 resultados son 4 bits. **WhatsApp a Francisco antes de 20:00** (lo pega antes en el chat). | — | **Lema 5.6, parte 2:** dónde entra $q_i\le\tfrac12$ (masa total $\le2$ por firma) y la suma sobre $2^B-1$ firmas. Una página en `augmented/paper/lema_firmas_incidencia.md`. **Pieza 9** (30–45 min): validar el contraejemplo del Thm G.2. |
| **vie 20** | Paso 7: el promedio de los logaritmos no pasa del logaritmo del promedio. | **LP de certificación, parte 1:** `augmented/certificacion_lp.py` resuelve la ec. (51); pruébalo en el testigo $n=3$ y en el Ej. 5.2. | — |
| **sáb 21** | Paso 8: **borrador 1 del lema** (enunciado y prueba) en el chat; lupa de revisor. | **LP, parte 2:** las 32 celdas de la malla $q=\tfrac12$ y las instancias heterogéneas de `results/encargos_2026-10-06/`: $LP_{cert}$, $AUG$ exacto, $LAM$ exacto, cocientes. CSV y figura. | — |
| **dom 22** | Versión final del lema (texto al soporte IA para typeset). Paso 9: Lema 5.4. | Figura para la sesión: $c^*(G)$, $9/8$, $499/462$ y $\log_2(G+1)$ en un solo eje. | **Árbitro del Lema 5.5 de A** (objeta o firma). |
| **lun 23** | Paso 10, si hay tiempo: diccionario con la prueba del manuscrito. **WhatsApp antes de 20:00:** lema (PDF) + pregunta (39). | Push. Línea de WhatsApp a Francisco con la tabla del LP y el enlace. | Enunciado y plan de prueba del teorema de la tasa $c^*(G)$ (media página; la prueba completa es de la semana 3). |
| **mar 24** | Ensayo en voz del lema (10 min). **16:00 guion congelado; ensayo 5+5; commit y push 17:30; 19:00 sesión.** | Ensayo; commit y push 17:30. | — |

## 4. WhatsApps a Francisco

- **jue 19, antes de 20:00 — A:** las ideas que anunció el 10-nov, en sus palabras, cada una con su etiqueta ("idea", "por verificar"), qué estamos verificando y la confirmación de la sesión del martes 24 a las 19:00. Si la promesa era de Héctor, lo manda Héctor.
- **lun 23, antes de 20:00 (víspera, §34-bis) — A:** el Lema 5.5 (PDF) con la pregunta (39). **Héctor:** la tabla del LP en una línea, con el enlace al repo.

## 5. Guion del martes 24 (borrador de orden)

1. A, 5 min: el Lema 5.5 con la prueba por rareza; pregunta (39).
2. Héctor, 5 min: el Lema 5.6 en sus palabras; la tabla del LP de certificación.
3. Héctor, 3 min: el notebook 31, una idea por celda; pregunta (40).
4. Preguntas (41) alcance y firmas, (42) declaración de uso de IA, (37) destino; (43) el Thm G.2, solo si Héctor validó el hallazgo; (44) cómo le llegan las correcciones menores.
5. Francisco sigue la lectura desde C.5.

**Qué no se dice:** "probamos $\Theta(\log G)$"; "el manuscrito está verificado"; ningún número del soporte IA sin la palabra "diagnóstico".

## 6. Válvulas

- El colchón ya se usó (A arrancó el martes 17). Un día en cero → al día siguiente se retoma el paso que tocaba; se cae primero el paso 10 (diccionario) y después el paso 9 (Lema 5.4); el Lema 5.5 no se cae.
- El lema no está final el domingo 22 → el WhatsApp del lunes dice "lema en escritura" y lleva el paso de rareza; se caen el 5.4 y el diccionario.
- El LP no cierra → salen la segunda vía, el 5.6 y la validación del Thm G.2; el LP pasa a la semana 2.
- Francisco cambia la fecha → la víspera se mueve con ella; el orden de las piezas no.

## 7. Registro diario (lo llena el soporte IA cuando cada quien reporta)

| Día | A: horas | A: paso cerrado | Héctor: horas | Héctor: cerrado |
|---|---|---|---|---|
| lun 16 | 0 | arranque movido al martes 17 | | |
| mar 17 | | | | |
| mié 18 | | | | |
| jue 19 | | | | |
| vie 20 | | | | |
| sáb 21 | | | | |
| dom 22 | | | | |
| lun 23 | | | | |
| mar 24 | | | | |
| dom 29 | | | | |
| lun 30 | | | | |
| mar 1-dic | | | | |

## 8. Soporte IA (solo con aprobación de A)

Acta y despacho del 10-nov; relanzamiento; mapa de verificación; archivo de construcción del lema; typeset del lema (sáb 21); guion (lun 23); lupa del lema y del 5.6. Nada va a Francisco sin que su dueño lo haya escrito y leído.
