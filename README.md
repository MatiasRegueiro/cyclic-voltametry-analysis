# CV Analyzer — Análisis de Voltametría Cíclica

**Randles–Ševčík · Nicholson (+ extensión de Lavagnini) — v1.5**

Programa interactivo de consola (Python 3) para el análisis cuantitativo de
voltametrías cíclicas: coeficientes de difusión (Dₒ, Dᵣ) por Randles–Ševčík y
constante heterogénea de transferencia de carga (k⁰) por el método de
Nicholson, con selección interactiva de línea de base sobre los gráficos.

Interfaz bilingüe (**Español / English**, se elige al inicio) y compatible con
potenciostatos **Gamry** (`.DTA`) y **Metrohm Autolab / NOVA** (`.txt` / `.csv`).

> Autor: Lic. Matías E. Regueiro Pschepiurca (FCEyN – UBA),
> en colaboración con Claude (Anthropic).

---

## Características

- **Flujo guiado en 11 pasos** con barra de progreso (`[■■■□□…] Paso 3 de 11`),
  sin limpiezas de pantalla ni pausas innecesarias: el programa solo se detiene
  ante ventanas interactivas o cuando hay advertencias que revisar.
- **Selección interactiva de línea de base** (P1–P4) sobre la curva, con picos
  autodetectados como guía (▲▼), botón *Deshacer*, ajuste manual de picos y
  reutilización de la línea de base entre archivos.
- **Randles–Ševčík**: ajuste ip vs √ν por rama (anódica y catódica) → Dₒ y Dᵣ
  con incertidumbre (± σ) y control de calidad (R² mínimo, pendientes
  negativas, D fuera del rango típico).
- **Nicholson / Lavagnini**: ajuste Ψ vs (πnFDν/RT)⁻¹ᐟ² → k⁰ ± σ. Dominio
  clásico 60–212 mV extendido a ~299 mV (Lavagnini & Magno, *Electroanalysis*
  2004, 16, 505); los puntos fuera del dominio clásico se marcan con ⚠ pero
  siguen siendo seleccionables.
- **Selección de rango flexible**: índices (`0-4`, `0,2,5`, `0-3,5-7`) o
  automática por umbral de ΔEp (`auto 80`; ≤ en Randles, ≥ en Nicholson).
- **Notación científica legible** (`2.88×10⁻⁶`) en consola, gráficos y resumen;
  la notación `e` se reserva para los archivos de datos (CSV/XLSX).
- **Conversión de escala de potencial** entre electrodos de referencia
  (Ag/AgCl, SCE, SHE, RHE con corrección de Nernst por T y pH, etc.).
- **Figuras listas para publicar**: 300 dpi, SVG opcional, paleta Okabe–Ito
  (apta para daltonismo) y pie con los parámetros experimentales
  (A, C, n, T, referencia) en cada figura exportada.
- **Perfil experimental** (`cv_profile.json`) guardado junto a los datos y
  reutilizable en corridas posteriores; confirmación editable de parámetros
  antes de analizar.
- **Salidas**: tabla de resultados por velocidad (`.xlsx` o `.csv`), curvas
  crudas del ciclo analizado, resumen en texto plano y todas las figuras
  (CVs individuales, CV combinado, correcciones de línea de base, ΔEp vs ν,
  Randles–Ševčík y Nicholson).

## Requisitos

- Python ≥ 3.9
- `numpy`, `pandas`, `matplotlib`, `scipy`
- `openpyxl` (solo si se exporta a `.xlsx`)
- Tkinter (backend gráfico; incluido en la mayoría de las instalaciones de
  Python; en Linux: `sudo apt install python3-tk`)

```bash
pip install numpy pandas matplotlib scipy openpyxl
```

## Uso

```bash
python cv_analysis.py
```

1. Elegir idioma y potenciostato (Gamry / Autolab).
2. Indicar la carpeta con los archivos de datos (se muestra ν junto a cada
   archivo Gamry) y la carpeta/formato de salida.
3. Ingresar los parámetros experimentales (área del WE, concentración, n,
   temperatura, electrodo de referencia) y confirmarlos — o reutilizar el
   perfil guardado.
4. Seleccionar el ciclo, revisar los CVs y marcar la línea de base de cada
   archivo (4 clics: P1–P2 rama anódica, P3–P4 rama catódica).
5. Elegir los rangos de ajuste para Randles–Ševčík y Nicholson (con ayuda de
   la tabla de ΔEp) y revisar los ajustes en pantalla.
6. Los resultados (tablas, figuras y resumen) quedan en la carpeta de salida.

## Métodos y referencias

- Randles, J. E. B. *Trans. Faraday Soc.* **1948**, 44, 327.
  Ševčík, A. *Collect. Czech. Chem. Commun.* **1948**, 13, 349.
- Nicholson, R. S. *Anal. Chem.* **1965**, 37, 1351.
- Lavagnini, I.; Antiochia, R.; Magno, F. *Electroanalysis* **2004**, 16, 505
  (parametrización de Ψ; se usa el coeficiente correcto 0.0021).
- Constantes F y R según CODATA 2018.

## Historial de versiones

- **v1.5** — Números siempre en decimal plano (sin `e+04`); preguntas S/N en
  una sola línea; `auto X` direccional (≤ en Randles, ≥ en Nicholson);
  dominio de Nicholson extendido a Lavagnini (60–299 mV) con puntos fuera del
  dominio clásico marcados con ⚠ pero seleccionables.
- **v1.4** — Selección automática por umbral de ΔEp (`auto X`); ν en el
  listado de archivos (Gamry); picos guía en la selección de línea de base;
  valores por defecto con ENTER; confirmación editable de parámetros;
  *Deshacer* en el ajuste de picos; leyendas descriptivas y ecuación completa
  de Nicholson; conteo final de archivos analizados/omitidos.
- **v1.3** — Flujo sin limpiezas de pantalla ni ENTERs innecesarios
  (checkpoints solo ante advertencias); barra de progreso (11 pasos); resumen
  persistente de parámetros; notación `×10ⁿ` unificada; advertencias
  accionables; pie con parámetros en las figuras; terminología unificada.
- **v1.2** — Versión base: lectura Gamry/Autolab, línea de base interactiva,
  Randles–Ševčík, Nicholson, internacionalización ES/EN, paleta Okabe–Ito.

## Licencia

Definir según preferencia (MIT es una opción habitual para herramientas
académicas). Si publicás resultados obtenidos con este programa, citá los
métodos originales listados arriba.
