# Plan hasta la sesión — jue 3-dic → mar 8-dic, 19:00 Praga (por confirmar)

**Autocontenido para Héctor.** Supersede las fechas de `2026-11-16-plan-hasta-sesion.md`; las piezas son las mismas. Fuente: acta del 1-dic (`2026-12-01-sesion-francisco.md`). **Horas de A:** 2 h diarias. **Regla de la semana: una pieza escrita por persona, enviada el lunes 7 antes de las 20:00.** Sin eso no hay sesión con contenido.

## 0. Qué pasó el 1-dic

Francisco recorrió en pizarrón la prueba del Lema 5.5 (apéndice C.3) y pidió pasar al **Lema 5.6**; después viene el redondeo, "lo difícil". No se le hicieron las preguntas del arbitraje. Van el 8-dic.

## 1. Piezas

| # | Pieza | Dueño | Entrega |
|---|---|---|---|
| 1 | **Lema 5.5 escrito**, con la prueba por rareza, una página, y cinco líneas que lo comparen con la prueba del pizarrón | A | lun 7, WhatsApp antes de 20:00 |
| 2 | **Lema 5.6 escrito** (firmas de incidencia), una página en `augmented/paper/lema_firmas_incidencia.md`, con enumeración exhaustiva en $n=3$, $B=2$ | Héctor | lun 7, WhatsApp antes de 20:00 |
| 3 | Validación del contraejemplo del Thm G.2 ($B=16$, $G=2^{12}$, $q=2^{-32}$: la cota de la prueba vale $q\cdot65536$; el Thm 4.6 da $q\cdot20479$), diez líneas | Héctor | lun 7 |
| 4 | Segunda vía de la tabla de deriva: `augmented/verificacion_manuscrito_s5.py` contra tu código del notebook 30 | Héctor | dom 6 |
| 5 | Las cinco preguntas del arbitraje, repartidas | A y Héctor | mar 8, en sesión |

## 2. Día por día

| Día | A (2 h) | Héctor |
|---|---|---|
| jue 3 | no hubo | no hubo |
| vie 4 | Paso 5: el puntaje promedio no pasa de $K$. Paso 6: bits | Lema 5.6: firma de incidencia; la inyección y por qué es inyectiva |
| sáb 5 | Paso 7: el promedio de los logaritmos. Paso 8: borrador del lema | Lema 5.6: dónde entra $q_i\le\tfrac12$; la página escrita |
| dom 6 | Versión final del Lema 5.5; el soporte IA la pasa a PDF. Árbitro del 5.6 de Héctor | Enumeración exhaustiva del 5.6. Árbitro del 5.5 de A |
| lun 7 | Cinco líneas: mi prueba frente a la del pizarrón. Pregunta 2. **WhatsApp antes de 20:00** con el lema | Validación del Thm G.2 (pieza 3). **WhatsApp antes de 20:00** con el lema |
| mar 8 | Ensayo de su demostración (5 min). Guion congelado 16:00; sesión 19:00 | Ensayo de su demostración (5 min). Push 17:30 |

**Ajuste del vie 4-dic.** El jueves no se trabajó; quedan cinco días. Meta acordada: **llegar con dos demostraciones hechas**, una por persona: el Lema 5.5 (A) y el Lema 5.6 (Héctor), cada una arbitrada por el otro. La segunda vía de la tabla de deriva (pieza 4) sale del camino crítico: se hace solo si sobra.

## 3. Las cinco preguntas para el 8-dic

1. Thm G.2, $q\le\tfrac12$: ¿cómo pasa el último paso de presupuesto esperado a presupuesto duro? (Héctor, solo si validó la pieza 3)
2. El Lema 5.5 nunca aprieta (máximo $0.53$ de la cota): ¿el LP de certificación está a una constante del óptimo? (A)
3. La tasa laminar exacta queda bajo $9/8$ y vale $0.905$ en $G=1024$: ¿tiende a 1? (Héctor, notebook 31)
4. La prueba del Lema 5.6 ya da $\sum_i(1-q_i)y_i\le2^B-1$, sin umbral: ¿se enuncia así? (Héctor)
5. §9.3 da $1.0082$ para BIN/LAM; la familia del repo llega a $10/9$. (Héctor)

Todo lo que venga del arbitraje del soporte IA se dice así: "lo marcó una lectura con IA; lo validamos nosotros en tal pieza".

## 4. Válvulas

- Un día en cero: se retoma el paso que tocaba; se caen primero las cinco líneas de comparación, nunca el lema.
- El lema no está final el domingo: el lunes sale lo que haya, con la etiqueta "en escritura".
- Viaje de Navidad: antes de salir se fija con Francisco la última sesión del año.

## 5. Registro diario

| Día | A: horas | A: paso cerrado | Héctor: cerrado |
|---|---|---|---|
| mar 1 | ≈2 | paso 4 cerrado; paso 5 a la mitad | |
| jue 3 | | | |
| vie 4 | | | |
| sáb 5 | | | |
| dom 6 | | | |
| lun 7 | | | |
| mar 8 | | | |
