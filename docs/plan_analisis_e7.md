# Plan de análisis de E7 — registrado ANTES de calcular

> **Nota sobre esta versión pública.** El plan se registró el 2026-11-06 en el
> repositorio de desarrollo, que no es público. Esta copia conserva sin cambios
> todas las decisiones, enmiendas, fechas y cifras. Solo se omitieron las
> referencias a notas internas de trabajo (bitácora y guía) y los nombres de
> quienes tomaron cada decisión.

**Fecha de decisión:** 2026-11-06, punto por punto, sobre las alternativas
revisadas el 01-02/11.
**Estado al registrar:** ninguna prueba estadística calculada sobre los datos de
E6. Sí se conocían las **tasas de éxito descriptivas** de la formal
y los resultados descriptivos de los experimentos adicionales (sin corte, downwash
por nivel). Todo lo que sigue se fijó sin mirar diferencias
pareadas, valores p ni intervalos.

El registro de este archivo (2026-11-06) es el **pre-registro** del análisis.
Cualquier cambio posterior se registra como enmienda fechada al final, con su
motivo, sin borrar el texto original.

---

## 0. Datos y estructura

| Conjunto | Corridas | Uso en E7 |
|---|---|---|
| Formal principal | 1080 = 3 inteligentes (KLD, DQN, polilla) × 3 mapas × 3 niveles de ruido (×1; ×2,5; ×5) × 30 + 3 baselines (lawnmower, trayectoria predefinida, random walk) × 3 mapas × ×1 × 30 | **Confirmatorio** |
| Formal, gemelas con downwash | 270 = 3 inteligentes × 3 mapas × ×1 × 30 | Confirmatorio de la pregunta 2 (§11f) |
| Sin corte | 1080 gemelas de la principal (1077/1080 idénticas bit a bit; 3 difieren < 0,2 mm: no determinismo de Gazebo) | Solo sensibilidad δ = 2 m (§7) |
| Downwash por nivel | 540 gemelas en ×2,5 y ×5 (810 con las del nominal) | Exploratorio, ya descrito |
| Piloto | 225 | **Fuera** del confirmatorio |

- **Instancia** = (mapa, nivel, repetición): fija fuente, despegue, turbulencia y
  ruido. Dentro de un nivel, todos los algoritmos vuelan las mismas 90 instancias
  (3 mapas × 30) → **pareado**. Entre niveles la semilla de escenario incluye el
  nivel → **grupos independientes**.
- **Resultado principal:** éxito = distancia ≤ δ = 3 m al final de algún paso,
  dentro de t_max = 300 s (congelados).
- **Exclusiones: ninguna.** Verificado: 1350/1350 válidas, 0 fallas de planta. Si
  el código de análisis encontrara una anomalía no vista, se informa y se analiza
  con y sin esa corrida.
- Los 3 mapas se juntan: cada uno aporta 30, así que la diferencia
  conjunta es exactamente el promedio de las tres por mapa (sin paradoja de
  Simpson).

## 1. Prueba de la tasa de éxito (decisión 1)

**Cochran Q** (ómnibus, dentro de cada nivel) + **McNemar** (por pares), en vez de
Kruskal-Wallis + Wilcoxon de la propuesta. **Desviación metodológica declarada:**
el éxito es binario y pareado; Kruskal-Wallis supone grupos independientes y
variables continuas. Se conserva el espíritu (ómnibus → pares → Holm → tamaño de
efecto).

## 2. Un solo método para p, intervalo y equivalencia (decisión 2)

Método de score pareado de **Tango** (1998, OJO: cita a verificar) para cada par:
- valor p = estadístico en diferencia 0 (= McNemar asintótico, sin corrección de
  continuidad);
- **IC 95 %** de la diferencia de éxito = inversión de la misma prueba;
- **equivalencia ±15 puntos** (TOST) = la misma prueba en −15 y +15.
Así p < 0,05 ⇔ el IC 95 % excluye el 0, y nunca se contradicen.
**McNemar exacto** en el anexo como verificación; toda discrepancia de veredicto
se declara.

Cuatro veredictos por par (tema 7): **distintos** / **equivalentes** / **distintos
pero dentro del margen** / **no concluyente** (se reporta).

## 3. Comparaciones múltiples (decisión 3)

- **3a.** Holm **por nivel de ruido**: ×1 = 15 pares (6 algoritmos); ×2,5 y ×5 = 3
  pares cada uno. Se declara que el error se controla dentro de cada nivel (sobre
  los 3 niveles, la probabilidad de al menos un falso positivo es ~14 %).
- **3b.** Familias propias (también por nivel) para la equivalencia (Holm sobre el
  mayor p unilateral de cada TOST) y para cada métrica secundaria.
- **3c.** Cochran Q se informa primero, **sin filtrar** a los pares.
- **3d.** Veredicto por Holm; el IC 95 % se informa **sin corregir**, declarado;
  los pares limítrofes (IC que excluye 0 con p de Holm ≥ 0,05) se señalan. La tabla
  muestra p sin corregir y p de Holm lado a lado.

## 4. Tiempo de localización (decisión 4)

- **4a.** Figura principal: **curva de éxito acumulado** (porcentaje que localizó
  antes de t), por algoritmo, un panel por nivel. Sin Kaplan-Meier: toda fallida
  llega a 300 s (verificado), así que KM se reduce a esta curva.
- **4b.** **Tiempo restringido** = t_loc si llegó, 300 s si no (conocido en todas
  las corridas). Pares con **Wilcoxon de rangos con signo pareado** (Pratt) + **r**
  + **media del tiempo restringido en segundos**; Holm por nivel en familia
  propia. Sin log-rank (ignora el pareo; pierde potencia si las curvas se cruzan).
  Advertencia escrita: el tiempo restringido **mezcla éxito y rapidez**, no es una
  confirmación independiente del éxito.
- **4c.** t_loc de las exitosas: solo descriptivo (mediana, rango), con la
  advertencia del sesgo de supervivencia; sin pruebas.
- **4d.** Sensibilidad a t_max, exploratoria: éxito en t = 100, 200 y 300 s leído
  de la curva. Excepción declarada: el KLD usa t_max para decidir (explora 0,6·t_max),
  así que su lectura en t < 300 no equivale a correrlo con ese t_max.

## 5. Robustez ante el ruido (decisión 5)

Dos preguntas: **(a)** ¿cae el éxito de cada algoritmo con sensor al subir el
ruido? **(b)** ¿cae más el de uno que el de otro?
- **5a.** Caída **relativa** (definición de la propuesta: (p₁ − p_k)/p₁) y
  **absoluta** (p₁ − p_k, en puntos), lado a lado; de ×1 a ×2,5 y de ×1 a ×5.
- **5b.** **Bootstrap estratificado:** se remuestrean instancias dentro de cada
  (mapa, nivel); cada instancia lleva juntos los resultados de los 3 algoritmos
  (respeta el pareo); cada nivel se remuestrea por separado (independencia).
  Responde (a) [6 intervalos] y (b) [6 intervalos]. **IC percentil 95 %** con el p
  de la misma distribución bootstrap. Holm en familias propias para (a) y (b).
  Si en un remuestreo p₁ = 0 (caída relativa indefinida) se informa y se cuenta.
- **5c.** Lecturas obligatorias: KLD — si no cae, es porque su éxito viene de
  explorar, no de inferir (sin corte: 0 % termina en la fuente); **no** se escribe
  "el KLD es robusto". DQN — entrenado solo con ruido nominal: su caída mide
  **generalización** a condiciones no entrenadas.
- **5d.** Potencia calculada antes de mirar (§13). Si (b) no sale significativa:
  "la parte de robustez de la hipótesis queda **sin confirmar por la resolución
  del diseño**", nunca "es falsa".
- No se agrega regresión logística mixta.

## 6. Análisis por mapa (decisión 6)

Solo **descriptivo**. Desviación declarada ("cada métrica y escenario" de la
propuesta): con 30 instancias por mapa la potencia es insuficiente (20-50 puntos).
- **6a.** Tablas de todas las métricas por algoritmo × nivel × mapa, sin p.
- **6b.** Gráfico de diferencias (bosque): por par, IC de Tango del mapa 1, 2, 3 y
  del conjunto (destacado), bandas ±15; uno por nivel; etiqueta "descriptivo, sin
  corrección múltiple".
- **6c.** Regla de lectura: se busca **consistencia del signo**; una inversión en
  un mapa es observación exploratoria, sin atribuir causa (en los mapas cambian a
  la vez obstáculos, viento y ruido base: efecto mapa = paquete).

## 7. Sensibilidad a δ, incluido δ = 2 m (decisión 7)

- δ = 2 m se calcula con las **1080 sin corte**, con la misma regla (distancia al
  final de cada paso). Factible en toda instancia: toda fuente queda a ≤ 1,41 m del
  centro de una celda. δ = 4 y 5 m con la formal (como estaba previsto).
- **7a.** Tabla de éxito con δ = 2 / 3 / 4 / 5 m + cambio respecto de 3 m.
- **7b.** IC de Tango por par en 2, 4 y 5 m, etiquetados "sensibilidad", sin Holm.
- **7c.** Regla: si veredictos y grupos de desempeño no cambian entre 2 y 5 m →
  "las conclusiones no dependen del δ elegido dentro de 2-5 m"; si cambian, se
  informa qué par y con qué δ, como limitación (p. ej. el espaciado del lawnmower,
  6 m = 2δ, garantiza 3 m pero no 2 m).
- Se declara: **cambiar δ en el análisis cambia el criterio, no el vuelo**
  (lawnmower, KLD y DQN siguen ajustados para 3 m).
- **7d.** Actualizar el comentario de `protocolo.yaml` ("solo hacia radios
  mayores") tras revisar todos sus usos; la formal y el valor congelado no se tocan.

## 8. Costo de cómputo y memoria (decisión 8)

- **8a.** Costo = tiempo de `decidir()` (sin Gazebo, CPU AMD Ryzen 7 5800X). Por
  corrida, la mediana; por algoritmo y nivel, mediana y rango + **percentil 95 por
  decisión**. Contexto: un paso de celda dura ~2 s de simulación → todos con
  margen de cientos de veces o más para tiempo real. Hardware declarado; se
  comparan proporciones.
- **8b.** Memoria en tres cifras: pico total (VmHWM, incluye librerías: decisión
  29/09), **incremento sobre la base** (menos la del random walk) y **tamaño del
  modelo** serializado. Se declara que la total mide sobre todo librerías.
- **8c.** Friedman + Wilcoxon (Pratt) + Holm **solo en el anexo**, por fidelidad a
  la propuesta, etiquetados "triviales".
- **8d.** Solo la matriz principal (1080).

## 9. Significancia y reporte (decisión 9)

- α = 0,05, bilateral (IC 95 %). TOST con dos unilaterales al 5 % ⇔ IC 90 % dentro
  de ±15 (declarado). Bootstrap al 95 %.
- p exactos con 3 decimales (o "p < 0,001"); sin corregir y Holm lado a lado.
- **Prohibido** "tendencia" o "marginalmente significativo".
- El tamaño de efecto (diferencia en puntos con IC, r, segundos) acompaña siempre
  al p.
- Sin veredictos de significancia en lo descriptivo/exploratorio (§4d, §6, §7, §8
  en el cuerpo): solo intervalos etiquetados.

## 10. Grupos de desempeño (decisión 10)

- **10a.** Grupo = conjunto **máximo** de algoritmos con todos sus pares no
  significativos tras Holm (Tango). Se informan con **letras compartidas**,
  asignadas de mayor a menor éxito observado ("a" contiene al de mayor éxito).
- **10b.** Nombre: "no distinguibles con este diseño", con la diferencia mínima
  detectable (§13) al lado; nunca "iguales" ni "empatados".
- **10c.** Sobre las letras se marcan los pares **equivalentes** (≡; los únicos con
  "desempeño práctico similar") y los **distintos pero dentro del margen**.
- **10d.** Grupos por nivel (6 en ×1; 3 en ×2,5 y ×5); sin mezclar niveles; sin
  letras en el análisis por mapa ni en la sensibilidad a δ. **Se agrega** una
  comparación **descriptiva** de los algoritmos con sensor en ×2,5 y ×5 contra las
  baselines (tasas lado a lado como grupos independientes; las baselines no leen
  el sensor y solo corrieron en ×1), sin letras ni veredicto.

## 11. Detalles técnicos (decisión 11)

- **11a.** r = Z/√N con N = 90 pares (empates incluidos), declarado.
- **11b.** Wilcoxon con método de **Pratt** para diferencias cero; aproximación
  normal sin corrección de continuidad; la implementación de scipy 1.8.0 se
  verifica contra un cálculo propio (si discrepan, vale el propio, documentado).
- **11c.** Bootstrap: 10 000 remuestreos, semilla fija **20261106**. Si algún p
  bootstrap cae en [0,045; 0,055] se repite con 100 000 y vale el segundo.
- **11d.** Par sin discordantes: p = 1, IC por inversión. En Cochran Q se informa
  cuántas instancias son concordantes (todos aciertan o todos fallan).
- **11e.** Conjuntos y exclusiones: ver §0.
- **11f.** **Downwash en la formal** (pregunta 2): por algoritmo con sensor, Tango
  (p + IC 95 %) y **TOST ±15** para la diferencia de éxito con/sin downwash sobre
  las 90 gemelas; Holm en familia propia (3). Lectura obligatoria: el downwash sí
  cambia trayectorias (idénticas solo 39-56 de 90 según el algoritmo, E6); que el
  éxito no cambie no significa que no actúe. El experimento por nivel queda
  exploratorio (el efecto no crece con el ruido; la hipótesis del pre-registro no
  se observa).
- **11g.** Con los resultados se guardan versiones (Python 3.10.12, scipy 1.8.0,
  numpy 1.21.5), semillas y commit del código. El análisis debe dar exactamente lo
  mismo al correrlo dos veces (test). Formato: % con 1 decimal, s enteros, p con 3
  decimales.

## 12. Verificación del código de análisis (decisión 12)

- **12a.** Tests con respuestas conocidas y **mutación** para cada función: Cochran
  Q (ejemplo a mano), Tango (ejemplos publicados de Tango 1998 y Fagerland et al.
  2014 [el plan decía 2013 por error; ver «Citas»], verificado el 2026-11-10), Wilcoxon-Pratt (propio vs scipy), Holm (0,010 /
  0,020 / 0,040 → rechaza los tres), letras (ejemplo construido a mano → a, a, ab, bc, c,
  d), bootstrap (30 por mapa y nivel; instancia con sus 3 algoritmos).
- **12b.** Identidades comprobadas en **todas** las tablas posibles con n = 90:
  Cochran Q con 2 algoritmos = McNemar; Tango(0) = McNemar asintótico;
  p < 0,05 ⇔ IC 95 % excluye 0; TOST significativo ⇔ IC 90 % ⊂ (−15, +15).
- **12c.** Verificación cruzada con statsmodels (Cochran Q, McNemar, Holm) en un
  entorno temporal con uv, sin tocar el entorno del benchmark ni el Python del sistema.
- **12d.** Simulación con la estructura del diseño, criterios fijados ahora:
  cobertura del IC de Tango 95 % ∈ [93,5; 96,5] %; error tipo I de McNemar/Tango
  ≤ 6 %; TOST con diferencia real = 15 → "equivalentes" ≤ 5 %; cobertura del
  bootstrap percentil ∈ [93,5; 96,5] %. Si falla el percentil → BCa, decidido
  antes de tocar los datos reales.
- **12e.** **Ensayo en seco** con datos sintéticos de la estructura exacta de la
  formal y una verdad plantada; el análisis completo debe recuperarla. Se revisa
  antes de la corrida real.
- **12f.** Orden: plan registrado (2026-11-06) → `analisis.py` + tests en verde →
  verificación (12c, 12d) → potencia (§13, commit) → ensayo en seco → **una sola
  corrida sobre los datos reales**. Un error hallado después se corrige, se
  declara y se conservan ambas versiones.

## 13. Potencia por simulación (decisión 13)

- **13a.** Sobre el **diseño**, con escenarios fijados ahora; **nunca** "potencia
  observada". Como las tasas descriptivas ya se vieron, los escenarios cubren un
  rango amplio, declarado.
- **13b.** Diferencia mínima detectable (80 % de potencia) para: pares en ×1 (15,
  Holm) y en ×2,5/×5 (3, Holm), con tasas base 20 / 35 / 50 % y proporción de
  instancias discordantes 20 / 40 / 60 %; probabilidad de declarar equivalencia
  con diferencia real 0 / 5 / 10 puntos; robustez (a) y (b), esta con correlación
  entre algoritmos dentro de la instancia baja / media / alta; downwash (3, Holm).
  Sin cálculo para el tiempo restringido (declarado).
- **13c.** **5 000 simulaciones de potencia por escenario** (margen ±1,1 puntos al
  95 % cerca de 80 %), semilla fija **20261107** (distinta de la del bootstrap),
  diferencias de 0 a 40 puntos de a 1, con el mismo código verificado de
  `analisis.py`.
- **13d.** La tabla va a la metodología, registrada antes de la corrida real; cada
  "no significativo" lleva su diferencia mínima detectable. No se usa para cambiar
  el diseño ni se recalcula tras ver los resultados.

## Citas a verificar antes de usar — VERIFICADAS (2026-11-10)

Las seis existen con esos datos (verificadas en sus PDF y DOI).
Hallazgos: (1) Fagerland et al. **2013** trata variantes de McNemar, NO el
intervalo de Tango; la cita que justifica Tango es Fagerland, Lydersen y Laake
(**2014**) Stat. Med. 33(16):2850-2875, que recomienda el «Tango asymptotic
score» (agregada). (2) Piepho (2004): nuestras letras = conjuntos máximos, sin
«barrido» (representa todas las afirmaciones). (3) Hayes et al. (2002, p. 261):
las tres subtareas confirmadas. (4) Burgués et al. (2019): 1,0 m/s confirmado;
la frase «su trabajo posterior concluye que una velocidad moderada mejora el
mapa» NO sale de este artículo: no usarla sin otra fuente.
§12a cumplido: `test_tango_ejemplos_publicados` (Tango 1998 §6.1-6.2 y
Fagerland 2014 tablas II, IV, V), en verde, mutación 4/4; NO cambia ningún
resultado de la corrida real.

## Enmiendas

Registradas DESPUÉS del pre-registro y ANTES de la corrida real. Ninguna se
decidió mirando resultados reales: surgieron al programar el análisis (lo que
los datos guardados permiten) y del ensayo con datos sintéticos.

**Enmienda 1 (2026-11-06) — §8a, percentil 95 del costo.** E6 guardó
solo la MEDIANA del tiempo de `decidir()` por corrida (`ms_por_paso`); las
series no guardan el tiempo de cada decisión. El "percentil 95 por decisión"
no se puede calcular. Se reemplaza por el **percentil 95 entre corridas de la
mediana por corrida**, junto a mediana y rango, declarando que el p95 por
decisión no se registró.

**Enmienda 2 (2026-11-06) — §8b, tamaño del modelo.** No está en la
tabla de E6. Se calcula aparte (`tesis_sim/tamano_modelo.py`), sin usar datos
de E6, con la definición del Módulo 2 (bytes de `pickle(estado_modelo())`):
DQN = pesos de la red (se informa además el tamaño de `modelo_final.pt`);
KLD = **cota** (estado tras integrar `muestras_max` lecturas en el centro del
mapa, donde cada una toca el máximo de celdas), porque su modelo crece durante
la corrida; polilla y baselines = estado tras `reiniciar`. Declarado.
*Corrección del texto (2026-11-06, mismo día):* lo de "tras `reiniciar`"
quedó mal escrito. Lo implementado y medido es el estado **al final de una
corrida de prueba** (fase piloto, nivel 0, repetición 0, `PilotoIdeal`), porque
el lawnmower arma su plan de ruta en la primera decisión y tras `reiniciar`
pesaba 4 B. La enmienda vale con esta corrección.

**Enmienda 3 (2026-11-06) — §3/§10, marca descriptiva de
equivalencia.** En el ensayo sintético, Holm sobre 15 pruebas de equivalencia
dejó "no concluyente" un par con diferencia 0 e IC 90 % [−11,3 ; 11,3]. Se
agrega la columna descriptiva **"IC 90 % dentro de ±15 sin Holm"** (también en
el downwash), análoga a "limítrofe". **El veredicto no cambia**: lo sigue dando
Holm (decisión 3).

**Enmienda 4 (2026-11-06, al lanzar la potencia, tras ver el diseño) — §13c, potencia exacta
donde se puede.** Para los pares, la equivalencia y el downwash, el p, el IC y el
TOST de Tango dependen solo de (b, c, n), así que la potencia se **calcula
exacta** sumando sobre las 4186 tablas (sin error de simulación), en lugar de
5000 simulaciones; las 5000 simulaciones quedan para la robustez (bootstrap).
Holm se acota: potencia con α/m (= Bonferroni, cota inferior: Holm rechaza
siempre que Bonferroni lo hace) y con α (cota superior, último paso de Holm).
Se agrega ψ = 10 % de discordancias a los escenarios (gemelas con downwash y
algoritmos parecidos discrepan poco).

**Enmienda 5 (2026-11-06, en el ensayo en seco) — §7c frente a §9 y
§10d.** El plan se contradecía: §7c concluye sobre δ comparando veredictos y
grupos entre 2 y 5 m, mientras §9 y §10d piden solo intervalos, sin veredictos
ni letras, en la sensibilidad a δ. Se resuelve así: el informe muestra por δ
**solo tasas e IC de Tango por par**, etiquetados "sensibilidad, sin Holm";
veredictos y grupos por δ se calculan **solo internamente** para aplicar la
regla §7c, y se informa una frase con qué par o grupo cambia y con qué δ.

**Enmienda 6 (2026-11-06, en el ensayo en seco; corrige una OMISIÓN del texto
registrado) — longitud, cobertura y error de localización.** Estas métricas se
decidieron ANTES del pre-registro (31/10: e_loc sin
comparar entre familias; documento del 02/11, A6 y B3: longitud y cobertura
separadas por resultado) pero no quedaron escritas en este plan, y el código no
las mostraba. Se agregan tal como estaban decididas, **solo descriptivas, sin
pruebas**: longitud y cobertura **separadas en exitosas y fallidas** (una
exitosa se corta antes); e_loc solo en las exitosas, **sin comparar entre
familias** (sin estimador propio es la posición final, acotada por δ), y para
las estrategias con estimador propio (KLD) la fracción de corridas exitosas con
ŝ a ≤ δ. También entran en las tablas por mapa (§6a). Además, la DMD de cada
par (§10b) se toma de la tabla registrada de la potencia, en la fila con el ψ
igual o mayor al observado (lado conservador), sin recalcular nada.


### Enmiendas POSTERIORES a la corrida real (solo documentación)

No cambian ningún cálculo, valor ni resultado; corrigen textos desactualizados.

**Enmienda 7 (2026-11-10) — §7d, comentario de
`protocolo.yaml`.** El comentario de `convergencia.delta_sensibilidad` dice
"solo hacia radios mayores", porque la corrida termina al entrar en δ. Quedó
desactualizado: §7 agregó δ = 2 m, calculado con las 1080 corridas **sin
corte**, que sí observan radios menores (la lista `delta_sensibilidad: [4.0,
5.0]` sigue siendo solo de radios mayores, y `config.py` exige que lo sea). **El
archivo NO se edita:** el manifiesto de E6 registra el SHA-256 de cada YAML de
configuración instalado (`runner.py`, `_CAMPOS_INVARIANTES`), y cambiar aunque
sea un comentario rompería la verificación de la corrida formal sin cambiar
ningún parámetro. La aclaración vale desde aquí y se declara en la metodología
de la tesis. Revisión de usos hecha: `config.py` (validación), `runner.py`
(cálculo y hash), `verificar_e6.py` (verificación).
