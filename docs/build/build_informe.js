// Genera el informe técnico SMRRDU (A4, una columna, referencias IEEE).
// Uso: cd docs/build && npm install docx && node build_informe.js   (lee analysis/out/)
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, ImageRun,
  AlignmentType, WidthType, ShadingType, BorderStyle, Footer, PageNumber,
  LevelFormat, VerticalAlign, SectionType, HeadingLevel,
} = require("docx");

const OUT = path.join(__dirname, "..", "..", "analysis", "out");   // figuras y resultados_fase1.json
const R = JSON.parse(fs.readFileSync(path.join(OUT, "resultados_fase1.json"), "utf8"));
const FONT = "Times New Roman";

// Márgenes de la plantilla IEEE A4 (mm → DXA)
const mm = (x) => Math.round((x * 1440) / 25.4);
const PAGE = { size: { width: 11906, height: 16838 }, margin: { top: 1418, bottom: 1701, left: 1701, right: 1418, header: 709, footer: 709 } };
const COL = 11906 - 1701 - 1418;

// ---------------------------------------------------------------- referencias
const REFS = {
  kitano: 'H. Kitano and S. Tadokoro, "RoboCup Rescue: A grand challenge for multiagent and intelligent systems," *AI Magazine*, vol. 22, no. 1, pp. 39–52, 2001.',
  ramchurn: 'S. D. Ramchurn, A. Farinelli, K. S. Macarthur, and N. R. Jennings, "Decentralized coordination in RoboCup Rescue," *The Computer Journal*, vol. 53, no. 9, pp. 1447–1461, 2010.',
  papa: 'C. H. Papadimitriou and J. N. Tsitsiklis, "The complexity of Markov decision processes," *Mathematics of Operations Research*, vol. 12, no. 3, pp. 441–450, 1987.',
  bernstein: 'D. S. Bernstein, R. Givan, N. Immerman, and S. Zilberstein, "The complexity of decentralized control of Markov decision processes," *Mathematics of Operations Research*, vol. 27, no. 4, pp. 819–840, 2002.',
  gerkey: 'B. P. Gerkey and M. J. Matarić, "A formal analysis and taxonomy of task allocation in multi-robot systems," *The International Journal of Robotics Research*, vol. 23, no. 9, pp. 939–954, 2004.',
  kaelbling: 'L. P. Kaelbling, M. L. Littman, and A. R. Cassandra, "Planning and acting in partially observable stochastic domains," *Artificial Intelligence*, vol. 101, no. 1–2, pp. 99–134, 1998.',
  puterman: 'M. L. Puterman, *Markov Decision Processes: Discrete Stochastic Dynamic Programming*. New York, NY, USA: Wiley, 1994.',
  vester: 'F. Vester, *The Art of Interconnected Thinking: Ideas and Tools for Tackling Complexity*. Munich, Germany: MCB Verlag, 2007.',
  brooks: 'R. A. Brooks, "A robust layered control system for a mobile robot," *IEEE Journal of Robotics and Automation*, vol. RA-2, no. 1, pp. 14–23, 1986.',
  ferguson: 'I. A. Ferguson, "TouringMachines: An architecture for dynamic, rational, mobile agents," Ph.D. dissertation, Computer Laboratory, Univ. of Cambridge, Cambridge, U.K., 1992.',
  muller: 'J. P. Müller and M. Pischel, "The agent architecture InteRRaP: Concept and application," German Research Center for Artificial Intelligence (DFKI), Saarbrücken, Germany, Res. Rep. RR-93-26, 1993.',
  qmdp: 'M. L. Littman, A. R. Cassandra, and L. P. Kaelbling, "Learning policies for partially observable environments: Scaling up," in *Proc. 12th Int. Conf. on Machine Learning (ICML)*, 1995, pp. 362–370.',
  smith: 'R. G. Smith, "The contract net protocol: High-level communication and control in a distributed problem solver," *IEEE Transactions on Computers*, vol. C-29, no. 12, pp. 1104–1113, 1980.',
};
const order = [];
function cite(s) {
  return s.replace(/\{@([a-z,]+)\}/g, (_, keys) => keys.split(",").map((k) => {
    if (!REFS[k]) throw new Error("ref " + k);
    if (!order.includes(k)) order.push(k);
    return `[${order.indexOf(k) + 1}]`;
  }).join(", "));
}

// ---------------------------------------------------------------- texto
function runs(text, base = {}) {
  const out = [];
  for (const p of cite(text).split(/(\*\*[^*]+\*\*|\*[^*]+\*|_\{[^}]+\}|\^\{[^}]+\})/)) {
    if (!p) continue;
    if (p.startsWith("**")) out.push(new TextRun({ text: p.slice(2, -2), bold: true, ...base }));
    else if (p.startsWith("*")) out.push(new TextRun({ text: p.slice(1, -1), italics: true, ...base }));
    else if (p.startsWith("_{")) out.push(new TextRun({ text: p.slice(2, -1), subScript: true, ...base }));
    else if (p.startsWith("^{")) out.push(new TextRun({ text: p.slice(2, -1), superScript: true, ...base }));
    else out.push(new TextRun({ text: p, ...base }));
  }
  return out;
}
const P = (t, o = {}) => new Paragraph({ children: runs(t), alignment: AlignmentType.JUSTIFIED, spacing: { after: 120, line: 252 } });
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });
const BUL = (t) => new Paragraph({ numbering: { reference: "bul", level: 0 }, children: runs(t), alignment: AlignmentType.JUSTIFIED, spacing: { after: 80, line: 252 } });
const EQ = (t) => new Paragraph({ children: runs(t), alignment: AlignmentType.CENTER, spacing: { before: 60, after: 60 } });
const TODO = (t) => new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { after: 40 }, children: [new TextRun({ text: t, italics: true, color: "7F6000", highlight: "yellow" })] });

let tNum = 0, fNum = 0;
const ROMAN = ["I", "II", "III", "IV", "V", "VI"];
const tCaption = (t) => [
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 120, after: 60 }, keepNext: true, children: [new TextRun({ text: `Tabla ${ROMAN[tNum++]}. `, bold: true }), new TextRun({ text: t, italics: true })] }),
];
function figure(file, widthIn, caption) {
  const buf = fs.readFileSync(path.join(OUT, file));
  const wPx = buf.readUInt32BE(16), hPx = buf.readUInt32BE(20);
  const w = Math.min(widthIn, 6.0) * 96, h = (w * hPx) / wPx;
  fNum++;
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 100 }, keepNext: true, children: [new ImageRun({ type: "png", data: buf, transformation: { width: w, height: h }, altText: { title: caption, description: caption, name: file } })] }),
    new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { before: 40, after: 120 }, children: [new TextRun({ text: `Figura ${fNum}. `, bold: true }), ...runs(caption, { italics: true })] }),
  ];
}
const border = { style: BorderStyle.SINGLE, size: 4, color: "000000" };
const borders = { top: border, bottom: border, left: border, right: border };
function table(headers, rows, widths, o = {}) {
  const size = o.size ?? 22;
  const cell = (txt, w, hdr, align, kn = true) => new TableCell({
    width: { size: w, type: WidthType.DXA }, borders, verticalAlign: VerticalAlign.CENTER,
    margins: { top: 30, bottom: 30, left: 80, right: 80 },
    children: [new Paragraph({ alignment: align, keepNext: kn, children: runs(String(txt), { size, bold: hdr || undefined }) })],
  });
  return [new Table({
    width: { size: widths.reduce((a, b) => a + b, 0), type: WidthType.DXA }, columnWidths: widths,
    rows: [
      new TableRow({ tableHeader: true, children: headers.map((h, i) => cell(h, widths[i], true, AlignmentType.CENTER)) }),
      ...rows.map((r, ri) => new TableRow({ cantSplit: true, children: r.map((c, i) => cell(c, widths[i], false, (o.align && o.align[i]) || AlignmentType.LEFT, ri < rows.length - 1)) })),
    ],
  }), new Paragraph({ spacing: { before: 0, after: 0, line: 200 }, children: [new TextRun({ text: "", size: 12 })] })];
}
const C = AlignmentType.CENTER, L = AlignmentType.LEFT;
const fmt = (x, d = 2) => Number(x).toFixed(d).replace(".", ",");
const fit = (ws) => { const s = ws.reduce((a, b) => a + b, 0); const k = COL / s; const r = ws.map((w) => Math.floor(w * k)); r[0] += COL - r.reduce((a, b) => a + b, 0); return r; };

// ---------------------------------------------------------------- datos
const byRank = [...R.variables].sort((a, b) => a.rank - b.rank);
const ALT = R.alternativas;

// ================================================================ CONTENIDO
const head = [], bodyA = [], figFull = [], bodyB = [];
let cur = bodyA;
const add = (...x) => cur.push(...x.flat());

// ---- título (una columna)
head.push(
  new Paragraph({ alignment: C, spacing: { after: 120 }, children: [new TextRun({ text: "Sistema Multiagente de Rescate y Respuesta ante Desastres Urbanos (SMRRDU)", size: 28, bold: true })] }),
);

// ---- Resumen
add(new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { after: 60 }, children: [
  new TextRun({ text: "Resumen. ", bold: true }),
  ...runs("Tras un sismo urbano, brigadas autónomas heterogéneas deben despejar vías, extinguir incendios y rescatar civiles mientras las réplicas cambian el entorno. Este trabajo delimita el problema como uno de decisión secuencial bajo observabilidad parcial con control descentralizado, cuya versión exacta (Dec-POMDP) es NEXP-completa. Se identifican doce variables externas e internas, se modelan sus relaciones causa-efecto y se priorizan con una matriz de Vester y una matriz ponderada robusta ante 10 000 perturbaciones de pesos; las prioritarias son las réplicas, el fuego, la composición de la flota, la entropía del conocimiento del mapa y el tiempo de respuesta. De tres arquitecturas se elige una híbrida por capas, formalizada como un POMDP por agente resuelto con la aproximación QMDP e iteración de valores, y coordinada con Contract-Net. En 690 episodios simulados, la arquitectura híbrida rescata al 86,3 % de los civiles frente al 82,1 % de la reactiva (p = 0,014); su ventaja crece a 10 puntos con sensores ruidosos y se mantiene, reducida, con un 50 % de mensajes perdidos. Un horizonte γ = 0,99 duplica el cómputo y empeora la supervivencia.", {}),
] }));
add(new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { after: 120 }, children: [
  new TextRun({ text: "Palabras clave: ", bold: true }),
  new TextRun({ text: "sistemas multiagente, POMDP, Dec-POMDP, RoboCup Rescue, arquitecturas híbridas, matriz de Vester." }),
] }));

// ---- I
add(H1("I. Introducción y Alcance"));
add(P("Tras un sismo, la respuesta de las primeras horas determina cuántas personas atrapadas sobreviven. Los equipos deben decidir con información incompleta qué calles despejar, qué incendios contener y a quién rescatar primero, mientras las réplicas modifican la red vial y el fuego se propaga. RoboCup Rescue convirtió este escenario en un banco de pruebas multiagente por combinar agentes heterogéneos, entorno hostil, comunicación limitada y conocimiento parcial {@kitano}; la coordinación descentralizada de tareas con restricciones espaciales y temporales es su núcleo {@ramchurn}. Este trabajo analiza el problema, selecciona una arquitectura y la evalúa experimentalmente."));
add(H2("A. Delimitación en Ciencias de la Computación"));
add(P("El problema combina tres áreas. (1) *Decisión secuencial bajo incertidumbre*: con observabilidad total, el problema de un agente es un MDP resoluble en tiempo polinomial, pero como los agentes no ven todo el mapa el modelo adecuado es un POMDP, PSPACE-completo en horizonte finito {@papa}. (2) *Coordinación distribuida*: el modelo exacto con varios agentes es un Dec-POMDP, NEXP-completo incluso con dos agentes {@bernstein}. (3) *Asignación dinámica de tareas* con capacidades y plazos, NP-difícil en su forma general {@gerkey}. Además, en una grilla de 20 × 20, solo las posiciones de 8 agentes generan 400^{8} ≈ 6,6 × 10^{20} combinaciones, lo que descarta la planificación exacta sobre el estado conjunto."));
add(P("**Supuestos.** La ciudad es una grilla 2D (por defecto 20 × 20) de calles, edificios, refugio, depósitos y bases; el tiempo es discreto, con episodios de *H* = 300 ticks. Las réplicas ocurren con probabilidad *p*_{r} por tick y bloquean calles o colapsan edificios; el fuego se propaga como autómata celular con probabilidad *p*_{f}; la salud de cada civil decae *δ* por tick; los agentes perciben en un radio *ρ* con probabilidad de omisión *p*_{fn} y se comunican con pérdida *p*_{loss}. Quedan fuera de alcance los mapas GIS reales y la física continua."));
add(H2("B. Necesidades técnicas y operativas"));
add(P("La Tabla I traduce las necesidades en requisitos verificables, para que la Sección V pueda comprobar su cumplimiento."));
add(tCaption("Necesidades técnicas (T) y operativas (O)"));
add(table(["", "Necesidad", "Requisito o métrica"], [
  ["T", "Latencia", "Reacción en el mismo tick; replanificación ≤ 50 ms por agente (demo en tiempo real)."],
  ["T", "Tolerancia a fallos", "Operar con agentes inmovilizados o hasta 30 % de mensajes perdidos; sin punto único de falla."],
  ["T", "Escalabilidad", "Costo por tick ~ lineal en el número de agentes; 20–40 agentes en grillas hasta 30 × 30."],
  ["T", "Modularidad y reproducibilidad", "Políticas intercambiables; semillas fijas y logs CSV por episodio."],
  ["O", "Supervivencia", "% de civiles rescatados con vida (métrica principal)."],
  ["O", "Rapidez", "Ticks entre la detección y la llegada de la brigada."],
  ["O", "Contención", "% de edificios consumidos por el fuego."],
  ["O", "Rutas críticas", "% de ticks con ruta transitable al refugio desde cada sector."],
  ["O", "Eficiencia", "Agua y combustible consumidos por civil salvado."],
], fit([300, 1500, 3200]), { align: [C, L, L] }));

// ---- II
add(H1("II. Análisis de Variables (Causa-Efecto y Priorización)"));
add(H2("A. Variables externas e internas"));
add(P("Las variables externas (E) pertenecen al entorno y ningún agente las controla; las internas (I) describen el estado, los recursos o los parámetros de decisión de los agentes (Tabla II). La incertidumbre del agente (I4) se mide con la entropía de su creencia *b*_{t}, que se actualiza por Bayes con cada observación {@kaelbling}:"));
add(EQ("*H*(*b*_{t}) = − Σ_{s∈S} *b*_{t}(*s*) log_{2} *b*_{t}(*s*)"));
add(tCaption("Variables del problema"));
add(table(["ID", "Variable", "Parámetro"], [
  ["E1", "Bloqueo de calles por réplicas", "*p*_{r} ∈ [0,005; 0,05]"],
  ["E2", "Propagación estocástica del fuego", "*p*_{f} ∈ [0,05; 0,30]"],
  ["E3", "Visibilidad reducida / ruido sensorial", "*ρ* ∈ {2,…,5}; *p*_{fn} ∈ [0; 0,4]"],
  ["E4", "Deterioro de la salud de civiles", "*δ* ∈ [0,2; 1,0]"],
  ["E5", "Densidad de civiles atrapados", "*N*_{c} ∈ [10; 60]"],
  ["E6", "Fiabilidad de la comunicación", "*p*_{loss} ∈ [0; 0,5]"],
  ["I1", "Capacidad de transporte", "*k* ∈ {1, 2, 3}"],
  ["I2", "Tiempo de respuesta", "*t*_{resp} (derivada)"],
  ["I3", "Combustible / agua", "*F*, *W* ∈ [0; máx]"],
  ["I4", "Conocimiento parcial del mapa", "*H*(*b*_{t}) en bits"],
  ["I5", "Factor de descuento γ", "γ ∈ {0,5; 0,9; 0,99}"],
  ["I6", "Tamaño y composición de la flota", "2–6 agentes por rol"],
], fit([400, 2600, 2000]), { align: [C, L, L] }));
add(H2("B. Relaciones causa-efecto"));
add(P("La Fig. 1 resume cómo interactúan las variables hasta producir el problema central: la pérdida de vidas por una respuesta tardía y mal priorizada. Destacan tres mecanismos. Primero, las réplicas cambian el mapa mientras la baja visibilidad y la pérdida de mensajes impiden enterarse (E1, E3, E6 → I4); las rutas planificadas quedan obsoletas, las brigadas convergen en los mismos desvíos y el tiempo de respuesta crece. Segundo, un incendio atendido tarde o con poca agua (E2, I3) colapsa edificios que bloquean calles, cerrando el bucle de refuerzo fuego → colapso → bloqueo → retraso → fuego. Tercero, con muchas víctimas y poca capacidad (E5, I1), una política miope o descoordinada duplica asignaciones; un γ bajo ignora objetivos lejanos, y uno alto exige más iteraciones de valor, que crecen aproximadamente como 1/(1 − γ) {@puterman}."));

// figura a todo el ancho
cur = figFull;
add(figure("causa_efecto.png", 6.6, "Diagrama causa-efecto: variables externas (rojo), internas (azul), efectos intermedios (naranja) y problema central. Las flechas discontinuas son retroalimentaciones."));
cur = bodyB;

add(H2("C. Priorización de variables"));
add(P("Se usaron dos pasos, calculados con un script reproducible del repositorio (analysis/fase1_priorizacion.py). Primero, una matriz de influencias de Vester {@vester}: el equipo calificó de 0 a 3 cuánto influye cada variable sobre cada otra; la suma por fila es la motricidad y por columna la dependencia, y con sus promedios (8,0) como umbrales cada variable cae en un cuadrante (Fig. 2). Segundo, una matriz ponderada con cuatro criterios de 1 a 5: impacto en la supervivencia (0,40, por ser la métrica principal), grado de participación según la motricidad reescalada (0,25), estocasticidad (0,20) y controlabilidad desde el diseño (0,15) (Tabla III)."));
add(figure("vester.png", 2.6, "Plano motricidad-dependencia de la matriz de Vester."));
add(tCaption("Priorización ponderada de variables"));
add(table(["#", "ID", "Act.", "Dep.", "Cuadrante", "Puntaje", "P(top 5)"],
  byRank.map((v) => [String(v.rank), v.id, String(v.activa), String(v.pasiva), v.cuadrante, fmt(v.puntaje), fmt(v.p_top5 * 100, 1) + " %"]),
  fit([350, 400, 450, 450, 1000, 650, 750]), { align: [C, C, C, C, C, C, C] }));
add(P(`**Sensibilidad.** Al sumar o restar 0,10 a cada peso, el conjunto de las cinco primeras variables no cambió en ${R.oat_top5_estable} de 8 casos; con 10 000 vectores de pesos de Dirichlet centrados en los originales, E1, E2, I6, I4 e I2 quedaron en el top 5 en al menos el 99,9 % de las muestras. La priorización es robusta frente a los pesos, aunque sus calificaciones de origen son juicio experto que la Sección V contrastará.`));
add(P("**Interpretación.** E1 es el motor del problema (máxima motricidad, casi sin dependencia), por lo que el modelo de transición debe representar las réplicas y una capa reactiva debe proteger al agente. E2, I4 y E5 son críticas: amplifican perturbaciones; en particular, I4 obliga a decidir sobre creencias y a usar la comunicación para reducir la entropía. I2 es la variable más dependiente: un efecto que se medirá, no una palanca. I6 es activa y controlable, y será un factor experimental. γ resulta indiferente en la red de influencias, lo que sugiere que su efecto sobre la supervivencia será moderado."));

// ---- III
add(H1("III. Evaluación de Alternativas de Solución"));
add(P("**S1. Reactiva pura.** Reglas por prioridad al estilo de la subsunción {@brooks} (evitar derrumbes, atender el objetivo visible más cercano, explorar) y rutas por búsqueda en anchura; costo O(|*G*|) por agente, sin modelo ni coordinación explícita."));
add(P("**S2. MDP centralizado con observabilidad total.** Un planificador central conoce el estado verdadero, asigna tareas con el método húngaro (O(*n*^{3})) y calcula políticas por iteración de valores. Es óptima solo si el supuesto de observabilidad se cumple, concentra cómputo y comunicación, y es un punto único de falla."));
add(P("**S3. Híbrida por capas con POMDP aproximado y comunicación estructurada.** Inspirada en TouringMachines {@ferguson} e InteRRaP {@muller}: una capa reactiva evade derrumbes en el mismo tick; una capa local mantiene la creencia *b*_{t} y decide por iteración de valores ponderada por la creencia (QMDP {@qmdp}); y una capa cooperativa en la que los coordinadores de sector fusionan observaciones y asignan tareas con Contract-Net {@smith}. Descompone el Dec-POMDP en POMDPs individuales acoplados por mensajes, sacrificando optimalidad global por un costo polinomial por agente."));
add(P("Se descartaron el Dec-POMDP exacto, por ser NEXP-completo {@bernstein}, y el aprendizaje por refuerzo multiagente, por su costo de entrenamiento y porque el enunciado exige iteración de valores o de políticas. La Tabla IV compara las tres alternativas."));
add(tCaption("Matriz de decisión ponderada (escala 1–5)"));
{
  const short = ["Optimalidad", "Robustez ante incertidumbre", "Complejidad / latencia", "Escalabilidad", "Tolerancia a fallos", "Alineación con el enunciado"];
  const rows = ALT.criterios.map((c, i) => [short[i], fmt(c.peso), ...c.puntajes.map(String)]);
  rows.push(["**Puntaje ponderado**", "", ...ALT.puntaje.map((x) => "**" + fmt(x) + "**")]);
  rows.push(["Gana en Monte Carlo", "", ...ALT.p_ganadora_mc.map((x) => Math.round(x * 100) + " %")]);
  add(table(["Criterio", "Peso", "S1", "S2", "S3"], rows, fit([2300, 600, 600, 600, 600]), { align: [L, C, C, C, C] }));
}
add(P(`Se elige **S3** (${fmt(ALT.puntaje[2])} frente a ${fmt(ALT.puntaje[0])} y ${fmt(ALT.puntaje[1])}), ganadora en el 100 % de 10 000 vectores de pesos perturbados. Es la única alternativa que responde a las variables prioritarias: su capa reactiva atiende E1 y E2, la creencia modela I4, la cooperación reduce la entropía y reparte la carga para bajar I2, e I6 queda configurable. S1 y S2 se conservan como línea base y cota superior para los experimentos.`));

// ---- IV
add(H1("IV. Formalización Matemática (MDP/POMDP y AEIO)"));
add(H2("A. Modelo de decisión secuencial"));
add(P("Cada agente móvil resuelve un POMDP ⟨*S*, *A*, *Z*, *T*, *O*, *R*, γ⟩:"));
add(BUL("**S:** posición y recursos del agente (combustible, agua, carga) y el estado oculto del mundo: bloqueo *B*_{j} ∈ {0, 1} de cada calle, intensidad del fuego *F*_{j} ∈ [0, 1] de cada edificio y civiles atrapados con su salud."));
add(BUL("**A:** {N, S, E, O, quedarse, rescatar, extinguir, despejar, descargar, recargar}; las acciones sobre un objetivo se ejecutan desde una celda vecina."));
add(BUL("**T:** una réplica ocurre con probabilidad *p*_{r} por tick y bloquea cada calle a distancia *d* ≤ 4 del epicentro con probabilidad *q*(1 − *d*/5); un edificio se enciende con probabilidad 1 − Π_{j}(1 − *p*_{f}*F*_{j}) según sus vecinos en llamas; la intensidad crece 0,04 por tick y al llegar a 1 el edificio colapsa, mata a sus ocupantes y bloquea cada calle vecina con probabilidad 0,5; la salud cae δ por tick (3δ si el edificio arde); un movimiento a una celda libre tiene éxito con probabilidad 1 − *slip*."));
add(BUL("**Z y O:** el agente observa las celdas a distancia ≤ ρ = 3, con *O*(*z* = 1 | *x* = 1) = 1 − *p*_{fn} y *O*(*z* = 1 | *x* = 0) = *p*_{fp}; detecta a un civil con probabilidad 1 − *p*_{fn} y estima su salud con ruido gaussiano (σ = 5)."));
add(BUL("**R:** llegar a la celda de acceso de una tarea vale 4 + 4(1 − *hp*/100) por un rescate, 2 + 2·P(fuego) (+1,5 por edificio vecino con civiles) por un incendio y entre 1,5 y 3,5 por un escombro según su cercanía a víctimas o al refugio; la tarea asignada vale el triple y cada paso cuesta 0,02. Por defecto γ = 0,95."));
add(P("La creencia se factoriza por celda y se actualiza con la regla de Bayes tras cada observación {@kaelbling}:"));
add(EQ("*b*_{t+1}(*x*) = η · *O*(*z* | *x*) · Σ_{x′} *T*(*x* | *x′*) · *b*_{t}(*x′*)"));
add(P("Si un civil conocido no se detecta dentro del campo visual, su probabilidad de presencia se corrige como *p* ← *p*·*p*_{fn} / (*p*·*p*_{fn} + 1 − *p*) y se descarta cuando *p* < 0,05. Como el POMDP exacto es PSPACE-completo {@papa}, la decisión usa la aproximación QMDP {@qmdp}: un MDP de navegación en el que avanzar a la celda *j* tiene probabilidad *p*_{ij} = (1 − *slip*)(1 − *b*_{t}(*B*_{j} = 1)), resuelto por iteración de valores (hasta ‖*V*_{k+1} − *V*_{k}‖ < ε(1 − γ)/γ) o de políticas sobre la ecuación de Bellman {@puterman}, con costo por paso *c*:"));
add(EQ("*V*(*i*) = max_{a} [ *c* + *p*_{ia}(*R*_{j} + γ*V*_{j}) + (1 − *p*_{ia}) γ*V*_{i} ]"));
add(P("En Contract-Net, el agente oferta por cada tarea la utilidad *u* = *v*·γ^{d}, donde *v* es su valor y *d* la distancia más corta sobre su creencia, y rechaza si estima que el civil no llegaría con vida."));
add(H2("B. Diseño multiagente (AEIO)"));
add(tCaption("Diseño multiagente según las dimensiones AEIO"));
add(table(["Dimensión", "Diseño"], [
  ["Agentes", "4 ambulancias (capacidad 2), 4 bomberos (12 cargas de agua), 4 unidades de escombros (3 ticks por bloqueo) y 4 coordinadores de sector. Los móviles tienen tres capas: reactiva, planificación local y cooperativa."],
  ["Entorno", "Grilla de 20 × 20 dinámica, estocástica y parcialmente observable; un refugio, 2 depósitos y 2 bases; combustible para 220 movimientos."],
  ["Interacciones", "Actos de habla FIPA-ACL (inform, cfp, propose, refuse, accept-proposal, reject-proposal, failure) con pérdida *p*_{loss} = 0,2; cada coordinador difunde su creencia fusionada cada 3 ticks."],
  ["Organización", "4 sectores (2 × 2) con un coordinador cada uno. Normas: una tarea por agente; sin confirmación en 2 ticks la tarea se reabre; reasignación tras 30 ticks; prioridad: recursos > tarea asignada > tareas propias > explorar zonas de alta entropía."],
], fit([1100, 3900]), { align: [L, L] }));

// ---- V
add(H1("V. Resultados Experimentales"));
add(H2("A. Diseño experimental e hipótesis"));
add(P("Se ejecutaron 690 episodios de 300 ticks: 30 por condición, con las semillas 0 a 29. Cada tick usa su propio generador aleatorio, de modo que todas las políticas enfrentan las mismas réplicas (números aleatorios comunes) y las comparaciones son pareadas (prueba *t* y de Wilcoxon). Las hipótesis fueron: **H1**, S3 rescata más civiles con vida que S1; **H2**, la brecha entre S3 y S2 crece con *p*_{fn} y *p*_{loss}; **H3**, γ = 0,99 no mejora la supervivencia respecto de γ = 0,9 pero aumenta el cómputo. Los datos y los registros por tick están en la carpeta results/ del repositorio."));
add(H2("B. Comparación de políticas"));
add(tCaption("Resultados de E1 (media ± IC 95 %, 30 episodios)"));
add(table(["Métrica", "S1 reactiva", "S2 oráculo", "S3 híbrida"], [
  ["Supervivencia", "0,821 ± 0,031", "0,965 ± 0,014", "**0,863 ± 0,033**"],
  ["Tiempo de respuesta [ticks]", "59,9 ± 2,7", "46,6 ± 2,2", "61,4 ± 2,9"],
  ["Edificios quemados [%]", "15,3 ± 3,7", "2,8 ± 0,8", "12,5 ± 3,7"],
  ["Disponibilidad de rutas", "0,71", "0,73", "0,72"],
  ["Recursos por rescate", "96,4 ± 4,3", "34,8 ± 2,2", "91,5 ± 3,5"],
  ["Mensajes por episodio", "39 600", "0", "13 970"],
  ["Cómputo por tick [ms]", "4,2", "3,7", "7,7"],
], fit([1900, 1050, 1050, 1050]), { align: [L, C, C, C] }));
add(P("S3 rescata 4,3 puntos más que S1 (*p* = 0,014; Wilcoxon *p* = 0,005), con lo que H1 se confirma. La reducción de edificios quemados es modesta (2,8 puntos; significativa con Wilcoxon, *p* = 0,038, pero no con la prueba *t*, *p* = 0,16) y el tiempo de respuesta no difiere (*p* = 0,28): la ventaja proviene de qué civiles se atienden, no de llegar antes. S3 además envía 65 % menos mensajes que la difusión de S1. El oráculo S2 supera a S3 en 10,1 puntos (*p* < 10^{-7}); esa brecha mide el costo de la observabilidad parcial. Todas las variantes cumplen el requisito de latencia: un tick completo de los 12 agentes de S3 toma 7,7 ms."));
add(H2("C. Análisis de sensibilidad"));
add(figure("sensibilidad.png", 6.4, "Supervivencia (media ± IC 95 %) ante (a) el factor de descuento, (b) el ruido sensorial y (c) la pérdida de mensajes."));
add(P("**Factor de descuento (H3).** En S2, γ = 0,99 no cambia la supervivencia (*p* = 0,13); en S3 la reduce en 3,4 puntos (*p* = 0,014), mientras el cómputo por tick sube de 6,8 a 14,0 ms y el tiempo de respuesta, de 58,1 a 73,4 ticks. Con un horizonte largo los agentes persiguen tareas lejanas de alto valor, lo que con información parcial resulta contraproducente: H3 se confirma, incluso con un efecto negativo."));
add(P("**Ruido sensorial (H2).** Al pasar *p*_{fn} de 0 a 0,4, S1 cae de 0,822 a 0,734 y S3 de 0,897 a 0,833: la ventaja de S3 sobre S1 llega a 10,0 puntos (*p* < 10^{-7}) y su brecha con S2 crece de 6,8 a 13,2 puntos, como predecía H2."));
add(P("**Pérdida de mensajes.** S3 pierde solo 1,5 puntos entre *p*_{loss} = 0 y 0,5; su ventaja sobre S1 baja de 6,7 a 3,9 puntos, pero sigue siendo significativa (*p* = 0,002), y su entropía media sube de 26,1 a 32,1 bits. S1 no empeora e incluso mejora levemente, posiblemente porque con menos difusión menos ambulancias convergen en el mismo civil. **Planificador.** La iteración de valores y la de políticas logran una supervivencia equivalente (*p* = 0,17), pero la segunda cuesta 2,8 veces más cómputo."));

// ---- VI
add(H1("VI. Conclusiones Propias"));
add(BUL("Decidir sobre creencias rinde más donde la incertidumbre es mayor: con sensores ruidosos S1 pierde 8,8 puntos y S3 solo 6,4, y la ventaja de S3 llega a 10 puntos. Esto confirma que la entropía del mapa (I4) es la variable puente identificada en la Fase I."));
add(BUL("La coordinación por Contract-Net resiste bien la pérdida de mensajes gracias a la reapertura de tareas sin confirmar, pero no es gratuita: con la mitad de los mensajes perdidos la ventaja de S3 se reduce casi a la mitad. Retransmitir las adjudicaciones o añadir coordinadores de respaldo podría recuperar esa diferencia."));
add(BUL("Un horizonte más largo no es mejor bajo incertidumbre: γ = 0,99 duplica el cómputo y empeora la supervivencia. La Fase I clasificó γ como variable indiferente; el experimento muestra que sí influye, a través del costo de cómputo y de la elección de tareas lejanas."));
add(BUL("La contención de incendios mejora menos de lo esperado (12,5 % frente a 15,3 % de edificios quemados, con significancia débil); romper el bucle fuego → colapso → bloqueo del análisis causa-efecto exige asignar bomberos antes, no solo coordinarlos mejor."));
add(BUL("La brecha de 10,1 puntos con el oráculo S2 cuantifica el precio de la observabilidad parcial y fija la meta para trabajos futuros, por ejemplo con métodos POMDP más precisos que QMDP."));

// ---- Referencias
add(H1("Referencias"));
order.forEach((k, i) => add(new Paragraph({
  alignment: AlignmentType.JUSTIFIED, spacing: { after: 40 }, indent: { left: 567, hanging: 567 },
  tabStops: [{ type: "left", position: 567 }],
  children: [new TextRun({ text: `[${i + 1}]\t` }), ...runs(REFS[k])],
})));
const unused = Object.keys(REFS).filter((k) => !order.includes(k));
if (unused.length) throw new Error("Referencias sin citar: " + unused);


const CV = (t, o = {}) => new Paragraph({ alignment: C, spacing: { before: o.before ?? 0, after: o.after ?? 0, line: o.line ?? 240 },
  children: [new TextRun({ text: t, bold: !!o.bold })] });
const logo = fs.readFileSync(path.join(__dirname, "logo_upc.jpg"));
const cover = [
  new Paragraph({ alignment: C, spacing: { after: 360 }, children: [new ImageRun({ type: "jpg", data: logo, transformation: { width: 97, height: 98 }, altText: { title: "Logo UPC", description: "Logo UPC", name: "logo" } })] }),
  CV("UNIVERSIDAD PERUANA DE CIENCIAS APLICADAS", { bold: true, after: 360 }),
  CV("FACULTAD DE INGENIERÍA", { after: 120 }),
  CV("PROGRAMA ACADÉMICO DE CIENCIAS DE LA COMPUTACIÓN", { after: 360 }),
  CV("TÓPICOS EN CIENCIAS DE LA COMPUTACIÓN", { after: 240 }),
  CV("CICLO 202620", { after: 480 }),
  CV("Sistema multiagente de rescate y respuesta ante desastres urbanos (SMRRDU)", { line: 360, after: 360 }),
  CV("TRABAJO FINAL", { bold: true, after: 720 }),
  CV("AUTOR(ES)", { bold: true, after: 240 }),
  CV("Bravo, Alessandro", { after: 180 }),
  CV("Hesse Pulache, Alessandro Elías (202318347)", { after: 180 }),
  CV("Vasquez Tinco, Nicole Yessenia (202322884)", { after: 1200 }),
  CV("Lima, 1 de diciembre de 2026", { bold: true }),
];
// ================================================================ DOCUMENTO
const footer = new Footer({ children: [new Paragraph({ alignment: AlignmentType.RIGHT, children: [new TextRun({ children: [PageNumber.CURRENT] })] })] });
const doc = new Document({
  creator: "Equipo SMRRDU", title: "SMRRDU - Informe técnico",
  styles: {
    default: { document: { run: { font: FONT, size: 24 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 24, bold: true }, paragraph: { spacing: { before: 280, after: 120 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 24, bold: true, italics: true }, paragraph: { spacing: { before: 200, after: 80 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [{ reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 360, hanging: 260 } } } }] }] },
  sections: [
    { properties: { page: PAGE }, children: cover },
    { properties: { type: SectionType.NEXT_PAGE, page: { ...PAGE, pageNumbers: { start: 1 } } }, footers: { default: footer }, children: [...head, ...bodyA, ...figFull, ...bodyB] },
  ],
});
Packer.toBuffer(doc).then((b) => { fs.writeFileSync(path.join(__dirname, "..", "Informe_SMRRDU.docx"), b); console.log("ok", order.length, "refs"); });
