import math
import os
import glob
import re
import numpy as np
import pandas as pd
import matplotlib
try:
    matplotlib.use("TkAgg")
except Exception:
    pass
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.widgets import Button
from scipy.stats import linregress
from scipy.signal import argrelextrema


# ══════════════════════════════════════════════════════════════════════════
# CONFIGURACIÓN GLOBAL
# ══════════════════════════════════════════════════════════════════════════

class _RepetirSeleccion(Exception):
    """Señal interna: el usuario pidió repetir la selección de línea de base.

    Se usa como señal de control entre corregir_baseline y procesar_baselines.
    Es preferible a un string mágico porque es explícita, tipeable y capturablecon
    `except _RepetirSeleccion` sin riesgo de colisión con otros RuntimeError.
    """


F = 96485.33212   # Constante de Faraday (C mol⁻¹), CODATA 2018
R = 8.314462618   # Constante universal de los gases (J mol⁻¹ K⁻¹), CODATA 2018

# Colores para la selección de línea de base (anódico y catódico)
_COL_A   = "#BF360C"   # naranja oscuro — rama anódica (forward)
_COL_C   = "#0D47A1"   # azul oscuro    — rama catódica (backward)

# Parámetros de detección de picos
_PICO_INICIO   = 0.10   # inicio de la ventana de búsqueda (fracción del semiciclo)
_PICO_FIN      = 0.80   # fin de la ventana de búsqueda
_PICO_UMBRAL   = 0.50   # mínimo catódico debe ser ≥ 50 % del mínimo absoluto

# Tabla de electrodos de referencia (clave: nombre, etiqueta, E_vs_SHE_V, requiere_pH)
ELECTRODOS_REF = {
    "1":  ("SHE",               "SHE",                        0.000,    False),
    "2":  ("NHE",               "NHE",                        0.000,    False),
    "3":  ("RHE",               "RHE",                        None,     True ),
    "4":  ("SCE",               "SCE (sat.)",                 0.241,    False),
    "5":  ("CSE",               "Cu/CuSO₄",                  0.314,    False),
    "6":  ("Ag/AgCl (sat.)",    "Ag/AgCl (KCl sat.)",        0.197,    False),
    "7":  ("Ag/AgCl (3 M)",     "Ag/AgCl (3.0 M KCl)",       0.22249,  False),
    "8":  ("MSE (K₂SO₄ sat.)", "Hg/Hg₂SO₄ (K₂SO₄ sat.)",  0.640,    False),
    "9":  ("MSE (H₂SO₄)",      "Hg/Hg₂SO₄ (0.5 M H₂SO₄)", 0.680,    False),
    "10": ("otro",              None,                          None,     False),
}


# ══════════════════════════════════════════════════════════════════════════
# FUNCIONES AUXILIARES
# ══════════════════════════════════════════════════════════════════════════

def _maximizar_ventana(fig=None) -> None:
    """Maximiza la ventana Tkinter y reajusta el figsize al DPI real.

    Sin este ajuste, en pantallas HiDPI (ej. 150 % de escala en Windows)
    matplotlib escala el contenido produciendo un efecto 'zoom' indeseado.
    Se usa after(150 ms) para esperar a que Tk aplique la geometría antes
    de releer las dimensiones reales de la ventana.
    Si el backend no es TkAgg el bloque falla silenciosamente (try/except).
    """
    try:
        mgr = fig.canvas.manager if fig is not None else plt.get_current_fig_manager()
        if not hasattr(mgr, "window"):
            return
        w = mgr.window
        w.update()
        sw  = w.winfo_screenwidth()
        sh  = w.winfo_screenheight()
        dpi = w.winfo_fpixels("1i")
        usable_h = sh - 104
        w.geometry(f"{sw}x{usable_h}+0+0")
        if fig is not None:
            def _resize():
                try:
                    w.update()
                    cw = w.winfo_width()
                    ch = w.winfo_height()
                    if cw > 100 and ch > 100:
                        fig.set_size_inches(cw / dpi, ch / dpi)
                        fig.set_dpi(dpi)
                        fig.canvas.draw_idle()
                except Exception:
                    pass
            w.after(150, _resize)
    except Exception:
        pass



def _sep(titulo: str = "", ancho: int = 68) -> None:
    """Imprime una línea divisoria con título centrado o sin él."""
    if titulo:
        pad = ancho - len(titulo) - 2
        izq, der = pad // 2, pad - pad // 2
        print(f"\n{'─' * izq} {titulo} {'─' * der}")
    else:
        print("─" * ancho)


def _leer_float(prompt: str, minimo: float = None, maximo: float = None) -> float:
    """Pide un número de punto flotante por consola con validación de rango.

    Repite la pregunta indefinidamente hasta que el valor sea convertible a
    float y esté dentro de [minimo, maximo]. Los límites son opcionales.
    """
    while True:
        try:
            v = float(input(prompt))
            if minimo is not None and v < minimo:
                print()
                lim = "0" if minimo < 1e-3 else (str(int(minimo)) if minimo == int(minimo) else str(minimo))
                print(f"  ⚠️  El valor debe ser mayor que {lim}.")
                print()
                continue
            if maximo is not None and v > maximo:
                print()
                lim = str(int(maximo)) if maximo == int(maximo) else str(maximo)
                print(f"  ⚠️  El valor debe ser menor o igual a {lim}.")
                print()
                continue
            return v
        except ValueError:
            print()
            print("  ⚠️  Ingrese un número válido.")
            print()


def _leer_int(prompt: str, minimo: int = 1, maximo: int = None) -> int:
    """Pide un número entero por consola con validación de rango."""
    while True:
        try:
            v = int(input(prompt))
            if v < minimo:
                print()
                print(f"  ⚠️  El valor debe ser mayor o igual a {minimo}.")
                print()
                continue
            if maximo is not None and v > maximo:
                print()
                print(f"  ⚠️  El valor debe ser menor o igual a {maximo}.")
                print()
                continue
            return v
        except ValueError:
            print()
            print("  ⚠️  Ingrese un número entero válido.")
            print()


def _fmt_sci(x: float) -> str:
    """Formatea un float en notación científica con superíndices Unicode.

    Ejemplo: _fmt_sci(2.88e-6) → '2.88×10⁻⁶'
    Devuelve str(x) si x es 0 o no finito.
    """
    if x == 0 or not math.isfinite(x):
        return str(x)
    e = int(math.floor(math.log10(abs(x))))
    m = x / 10**e
    sup = "".join("⁰¹²³⁴⁵⁶⁷⁸⁹"[int(d)] for d in str(abs(e)))
    if e < 0: sup = "⁻" + sup
    return f"{m:.2f}×10{sup}"


def _info_box(fig, txt: str, *, fc: str = "#E3F2FD", ec: str = "#1565C0") -> None:
    """Cartel de instrucciones uniforme en esquina superior izquierda.

    Todos los gráficos interactivos usan el mismo estilo para coherencia visual.
    """
    fig.text(0.02, 0.97, txt,
             ha="left", va="top", fontsize=9.5,
             bbox=dict(boxstyle="round,pad=0.5", fc=fc, ec=ec, alpha=0.95),
             multialignment="left")


def _sci_fmt_ax(ax) -> None:
    """Aplica notación científica con ×10ⁿ en el eje Y del gráfico dado.

    Usa ScalarFormatter(useMathText=True) de matplotlib, que renderiza el
    multiplicador como ×10⁻⁶ en lugar del "1e-6" predeterminado.
    Funciona tanto en pantalla como al guardar el PNG con savefig.
    """
    from matplotlib.ticker import ScalarFormatter
    sf = ScalarFormatter(useOffset=True, useMathText=True)
    sf.set_scientific(True)
    sf.set_powerlimits((0, 0))
    ax.yaxis.set_major_formatter(sf)


def _limpiar() -> None:
    os.system("cls" if os.name == "nt" else "clear")


def _pausa_y_limpiar(msg: str = "  Pulse ENTER para continuar…") -> None:
    print()
    input(msg)
    _limpiar()



def seleccionar_archivos() -> tuple:
    """Sección 1. Pide una carpeta y devuelve (carpeta, lista_de_rutas_DTA).

    Busca archivos *.DTA y *.dta (insensible a mayúsculas) y los ordena
    alfabéticamente para garantizar orden reproducible.
    """
    _sep("1. SELECCIÓN DE ARCHIVOS 📂")
    print()
    print("  Coloque todos los archivos .DTA a analizar en una misma carpeta.")
    print("  Luego ingrese la ruta de esa carpeta a continuación.")
    print()
    while True:
        carpeta = input("  Ruta de la carpeta con archivos .DTA:\n  > ").strip()
        carpeta = os.path.expanduser(carpeta)
        if not os.path.isdir(carpeta):
            print()
            print("  ⚠️  Ruta no encontrada. Intente de nuevo.")
            print()
            continue
        archivos = sorted(set(
            glob.glob(os.path.join(carpeta, "*.DTA")) +
            glob.glob(os.path.join(carpeta, "*.dta"))
        ))
        if not archivos:
            print()
            print("  ⚠️  No se encontraron archivos .DTA en esa carpeta.")
            print()
            continue
        print(f"\n  📂 {len(archivos)} archivo(s) encontrado(s):")
        print()
        for i, a in enumerate(archivos, 1):
            print(f"     {i:2d}. {os.path.basename(a)}")
        return carpeta, archivos



def seleccionar_carpeta_resultados(carpeta_entrada: str) -> str:
    """Sección 2. Pregunta dónde guardar los resultados y en qué formato.

    Por defecto crea 'resultados_voltametria/' dentro de la carpeta de entrada.
    Devuelve (ruta_carpeta, fmt) donde fmt es 'xlsx' o 'csv'.
    """
    _sep("2. CARPETA DE RESULTADOS 💾")
    print()
    por_defecto = os.path.join(carpeta_entrada, "resultados_voltametria")
    print(f"  Los archivos procesados se guardarán por defecto en:\n  {por_defecto}")
    print()
    ruta = input("  Si lo prefiere, ingrese una ruta personalizada,\n"
                 "  o bien pulse ENTER para usar la carpeta predeterminada:\n"
                 "  > ").strip()
    ruta = os.path.expanduser(ruta) if ruta else por_defecto
    os.makedirs(ruta, exist_ok=True)
    print()
    print(f"  💾 Los resultados y archivos procesados se guardarán en:\n     {ruta}")
    print()
    print("  Formato de los archivos de resultados:")
    print()
    print("    1) Excel (.xlsx)  — recomendado")
    print("    2) CSV  (.csv)    — compatible con cualquier software")
    print()
    while True:
        fmt_op = input("  Elija el formato [1 | 2]: ").strip()
        if fmt_op == "1":
            fmt = "xlsx"
            print()
            print("  ✅ Se guardarán archivos Excel (.xlsx)")
            break
        if fmt_op == "2":
            fmt = "csv"
            print()
            print("  ✅ Se guardarán archivos CSV (.csv)")
            break
        print()
        print("  ⚠️  Opción inválida.")
        print()
    return ruta, fmt



def _pedir_area() -> float:
    """Sección 3.1. Pide el área del electrodo de trabajo en cm².

    Acepta cuatro formas de entrada: área en cm², área en mm², radio
    (mm o cm) y diámetro (mm o cm). Siempre devuelve el área en cm².
    """
    _sep("3.1  Área del electrodo de trabajo (WE) ⚙️")
    print()
    print("    1) Área del WE (en cm²)")
    print("    2) Área del WE (en mm²)")
    print("    3) Radio del WE")
    print("    4) Diámetro del WE")
    while True:
        print()
        op = input("  Elija una opción [1 | 2 | 3 | 4]: ").strip()
        if op == "1":
            print()
            return _leer_float("  Ingrese el área del electrodo de trabajo (WE) en cm²: ", minimo=1e-10)
        if op == "2":
            print()
            A_mm2 = _leer_float("  Ingrese el área del electrodo de trabajo (WE) en mm²: ", minimo=1e-10)
            A = A_mm2 * 1e-2
            print()
            print(f"  → El área del electrodo de trabajo (WE) es: {_fmt_sci(A)} cm²  ({A:.2e} cm²)")
            print()
            return A
        if op in ("3", "4"):
            dim = "radio" if op == "3" else "diámetro"
            print()
            print(f"  Unidades del {dim} del electrodo de trabajo (WE):")
            print()
            print("    1) mm")
            print("    2) cm")
            print()
            u = input("  Elija una unidad [1 | 2]: ").strip()
            while u not in ("1", "2"):
                print()
                print("  ⚠️  Opción inválida.")
                print()
                u = input("  Elija una unidad [1 | 2]: ").strip()
            print()
            etq = "Radio" if op == "3" else "Diámetro"
            unidad_str = "mm" if u == "1" else "cm"
            if op == "4" and u == "1":
                print("  💡 Diámetros estándar comunes: 1.0 mm, 1.6 mm, 3.0 mm, 10.0 mm")
                print()
            val = _leer_float(f"  Ingrese el {etq.lower()} del electrodo de trabajo (WE) en {unidad_str}: ", minimo=1e-6)
            val_cm = val / 10.0 if u == "1" else val
            r_cm = val_cm if op == "3" else val_cm / 2.0
            A = np.pi * r_cm ** 2
            print()
            print(f"  → El área del electrodo de trabajo (WE) es: {_fmt_sci(A)} cm²  ({A:.2e} cm²)")
            print()
            return A
        print()
        print("  ⚠️  Opción inválida.")


def _pedir_concentracion() -> float:
    """Sección 3.2. Pide la concentración de la especie redox.

    Acepta nM, µM, mM o M. Devuelve el valor en mol/cm³
    (unidad coherente con el sistema interno: cm, A, s).
    """
    _sep("3.2  Concentración de la especie redox ⚙️")
    print()
    print("  Unidades para la concentración de la especie redox:")
    print()
    print("    1) nM")
    print("    2) µM")
    print("    3) mM")
    print("    4) M")
    while True:
        print()
        u = input("  Elija una unidad [1 | 2 | 3 | 4]: ").strip()
        if u not in ("1", "2", "3", "4"):
            print()
            print("  ⚠️  Opción inválida.")
            continue
        unames = {"1": "nM", "2": "µM", "3": "mM", "4": "M"}
        print()
        val = _leer_float(f"  Concentración de la especie redox en {unames[u]}: ", minimo=1e-15)
        factores = {"1": 1e-9 / 1e3, "2": 1e-6 / 1e3, "3": 1e-3 / 1e3, "4": 1.0 / 1e3}
        C = val * factores[u]
        print()
        print(f"  → Concentración: {_fmt_sci(C)} mol/cm³  ({C:.2e} mol/cm³)")
        print()
        return C


def _pedir_n() -> int:
    _sep("3.3  Número de electrones ⚙️")
    print()
    n = _leer_int("  Número de electrones transferidos (n): ", minimo=1)
    print()
    return n


def _pedir_temperatura() -> float:
    _sep("3.4  Temperatura ⚙️")
    print()
    print("  Unidades de la temperatura (T):")
    print()
    print("    1) Kelvin  (K)")
    print("    2) Celsius (°C)")
    print("    3) Fahrenheit (°F)")
    while True:
        print()
        u = input("  Elija una unidad [1 | 2 | 3]: ").strip()
        if u == "1":
            print()
            return _leer_float("  Ingrese la temperatura en Kelvin (K): ", minimo=1e-6)
        if u == "2":
            print()
            Tc = _leer_float("  Ingrese la temperatura en Celsius (°C): ", minimo=-273.14)
            T  = Tc + 273.15
            print()
            print(f"  → {Tc:.1f} °C corresponden a {T:.2f} K")
            print()
            return T
        if u == "3":
            print()
            Tf = _leer_float("  Ingrese la temperatura en Fahrenheit (°F): ", minimo=-459.66)
            T  = (Tf - 32) * 5 / 9 + 273.15
            print()
            print(f"  → {Tf:.1f} °F corresponden a {T:.2f} K")
            print()
            return T
        print()
        print("  ⚠️  Opción inválida.")


def _pedir_referencia(T: float = 298.15) -> dict:
    """Sección 3.5. Pide el electrodo de referencia y devuelve su potencial vs. SHE.

    El parámetro T (en K) se usa para calcular la pendiente de Nernst del RHE:
        E(RHE) = −(RT/F)·ln(10)·pH
    en lugar del factor fijo 0.05916 V (válido solo a 25 °C).

    Devuelve un dict con 'nombre', 'etiqueta' y 'E_vs_SHE' (en V).
    """
    _sep("3.5  Electrodo de referencia (RE) ⚙️")
    print()

    ELECTRODOS = ELECTRODOS_REF

    filas_menu = [
        ("1",  "Standard hydrogen electrode (SHE)",    "E = 0.000 V vs. SHE"),
        ("2",  "Normal hydrogen electrode (NHE)",       "E ≈ 0.000 V vs. SHE"),
        ("3",  "Reversible hydrogen electrode (RHE)",   "E = −0.05916·pH  (25 °C)"),
        ("4",  "Saturated calomel electrode (SCE)",     "E = +0.241 V vs. SHE"),
        ("5",  "Copper–copper(II) sulfate (CSE)",       "E = +0.314 V vs. SHE"),
        ("6",  "Ag/AgCl (KCl saturado)",               "E = +0.197 V vs. SHE"),
        ("7",  "Ag/AgCl (3.0 M KCl)",                  "E = +0.22249 V vs. SHE"),
        ("8",  "Hg/Hg₂SO₄ (K₂SO₄ saturado, MSE)",    "E = +0.640 V vs. SHE"),
        ("9",  "Hg/Hg₂SO₄ (0.5 M H₂SO₄, MSE)",      "E = +0.680 V vs. SHE"),
        ("10", "Otro (ingresar manualmente)",           ""),
    ]

    print("  Seleccione el electrodo de referencia (RE) utilizado:")
    print()
    max_desc = max(len(d) for _, d, _ in filas_menu)
    for clave, desc, pot in filas_menu:
        sufijo = f"  [{pot}]" if pot else ""
        print(f"    {clave:>2}) {desc:<{max_desc}}{sufijo}")
    print()
    print("  Si pulsa ENTER sin seleccionar, se usará Ag/AgCl (3.0 M KCl) por defecto.")
    print()
    while True:
        eleccion = input("  Opción [1–10 o ENTER]: ").strip()
        if eleccion == "":
            eleccion = "7"

        if eleccion not in ELECTRODOS:
            print()
            print("  ⚠️  Opción inválida (1–10).")
            print()
            continue

        nombre, etiqueta, E_vs_SHE, requiere_pH = ELECTRODOS[eleccion]

        if requiere_pH:
            pH = _leer_float("  pH de la solución [0–14]: ",
                             minimo=0.0, maximo=14.0)
            # Pendiente de Nernst a temperatura real: (RT/F)·ln(10)
            E_vs_SHE = -(R * T / F) * 2.302585 * pH
            etiqueta = f"RHE (pH {pH:.2f}, {T:.1f} K)"
            print(f"  → E(RHE) = {E_vs_SHE:.5f} V vs. SHE")

        elif eleccion == "10":
            nombre   = input("  Nombre del electrodo: ").strip() or "ref"
            E_vs_SHE = _leer_float("  Potencial vs. SHE (V): ")
            etiqueta = f"{nombre} (E = {E_vs_SHE:+.4f} V vs. SHE)"

        print()
        print(f"  ✅ Seleccionado: {etiqueta}  (E = {E_vs_SHE:+.5f} V vs. SHE)")
        return {"nombre": nombre, "etiqueta": etiqueta, "E_vs_SHE": E_vs_SHE}


def _pedir_conversion_referencia(ref_exp: dict) -> tuple:
    _sep("3.6  Conversión de escala de potencial (opcional) ⚙️")
    print()
    print(f"  Electrodo experimental: {ref_exp['etiqueta']}")
    print()
    print("  ¿Desea convertir los potenciales a otro electrodo de referencia")
    print("  para los gráficos y la tabla de resultados?")
    print()
    while True:
        resp = input("  [S/N]: ").strip().lower()
        if resp in ("s", "n"):
            break
        print()
        print("  ⚠️  Ingrese S para sí o N para no.")
        print()

    if resp == "s":
        print("  Seleccione el electrodo de DESTINO:")
        ref_graf = _pedir_referencia(T=ref_exp.get("T", 298.15))
        offset   = ref_exp["E_vs_SHE"] - ref_graf["E_vs_SHE"]
        print(f"  ✅ Conversión activa:")
        print(f"     {ref_exp['etiqueta']}  →  {ref_graf['etiqueta']}")
        print(f"     Offset: {offset:+.5f} V")
        return ref_graf, offset
    return ref_exp, 0.0


def solicitar_parametros() -> dict:
    """Sección 3. Recopila todos los parámetros experimentales del usuario.

    El orden es deliberado: la temperatura (T) se pide antes del electrodo
    de referencia para que el cálculo del RHE use la T correcta.

    Devuelve un dict con A, C, n, T, ref, ref_grafico, offset_V, referencia.
    """
    _sep("3. PARÁMETROS EXPERIMENTALES ⚙️")
    A   = _pedir_area()
    C   = _pedir_concentracion()
    n   = _pedir_n()
    T   = _pedir_temperatura()
    ref = _pedir_referencia(T)
    ref_graf, offset = _pedir_conversion_referencia(ref)

    return {
        "A":           A,
        "C":           C,
        "n":           n,
        "T":           T,
        "ref":         ref,
        "ref_grafico": ref_graf,
        "offset_V":    offset,
        "referencia":  ref_graf["etiqueta"],
    }



def _leer_curvas_dta(ruta: str) -> dict:
    """Sección 4. Lee todos los ciclos de un archivo Gamry .DTA.

    Formato de línea de datos (separado por tabuladores):
        [0]=''  [1]=Pt  [2]=T  [3]=Vf(V)  [4]=Im(A)  ...

    Cada ciclo está precedido por una línea 'CURVE{N}\t...' seguida de
    2 líneas de encabezado que se saltean. Los datos se acumulan hasta
    encontrar el siguiente marcador CURVE o el fin del archivo.

    Devuelve {num_ciclo: DataFrame(Vf[V], Im[A])}.
    """
    curvas: dict      = {}
    ciclo_actual      = None
    skip_encabezados  = 0
    filas: list       = []

    with open(ruta, encoding="latin-1", errors="replace") as fh:
        for linea in fh:
            linea = linea.rstrip("\r\n")

            m = re.match(r"^CURVE(\d+)\t", linea)
            if m:
                if ciclo_actual is not None and filas:
                    arr = np.array(filas, dtype=float)
                    curvas[ciclo_actual] = pd.DataFrame(
                        {"Vf": arr[:, 0], "Im": arr[:, 1]}
                    )
                ciclo_actual    = int(m.group(1))
                skip_encabezados = 2
                filas            = []
                continue

            if ciclo_actual is None:
                continue
            if skip_encabezados > 0:
                skip_encabezados -= 1
                continue

            partes = linea.split("\t")
            if len(partes) < 5:
                continue
            try:
                potencial = float(partes[3])
                corriente = float(partes[4])
                filas.append((potencial, corriente))
            except ValueError:
                continue

    if ciclo_actual is not None and filas:
        arr = np.array(filas, dtype=float)
        curvas[ciclo_actual] = pd.DataFrame({"Vf": arr[:, 0], "Im": arr[:, 1]})

    return curvas



def _leer_scanrate(ruta: str) -> float:
    """Sección 5. Lee la velocidad de barrido del encabezado del .DTA.

    La línea SCANRATE contiene el valor sin redondear en V/s o mV/s.
    Devuelve el valor en V/s con la precisión completa del float.
    """
    with open(ruta, encoding="latin-1", errors="replace") as fh:
        for linea in fh:
            if linea.startswith("SCANRATE"):
                partes      = linea.split("\t")
                valor       = float(partes[2].strip())
                descripcion = partes[3].strip() if len(partes) > 3 else ""
                return valor / 1000.0 if "mV/s" in descripcion else valor
    raise ValueError(f"SCANRATE no encontrado en '{os.path.basename(ruta)}'.")


def leer_todos_los_archivos(archivos: list) -> list:
    _sep("4–5. LECTURA DE ARCHIVOS .DTA")
    print()
    CN, CV, CC = 44, 20, 7   # anchos de columna: Archivo, Velocidad, Ciclos
    print(f"  {'Archivo':<{CN}}  {'ν (mV/s) | ν (V/s)':<{CV}}  Ciclos")
    print(f"  {'-'*CN}  {'-'*CV}  {'-'*CC}")
    registros = []

    for ruta in archivos:
        nombre = os.path.basename(ruta)
        try:
            nu     = _leer_scanrate(ruta)
            curvas = _leer_curvas_dta(ruta)
            if not curvas:
                print(f"  ⚠️  {nombre}: sin ciclos. Omitiendo.")
                continue
            registros.append({"nombre": nombre, "nu": nu, "curvas": curvas})
            nu_str = f"{nu*1000:.4g} | {nu:.4g}"
            nc     = max(curvas.keys())
            print(f"  ✅ {nombre:<{CN}}  {nu_str:<{CV}}  {nc} ciclo(s)")
        except Exception as exc:
            print(f"  ⚠️  {nombre}: {exc}")

    if not registros:
        raise RuntimeError("No se pudo leer ningún archivo .DTA.")

    registros.sort(key=lambda r: r["nu"])
    return registros



def seleccionar_ciclo(registros: list) -> int:
    _sep("6. SELECCIÓN DEL CICLO")
    print()
    max_ciclos = min(max(r["curvas"].keys()) for r in registros)
    print(f"  Ciclos disponibles en todos los archivos: 1 – {max_ciclos}")
    print()
    return _leer_int(
        f"  ¿Qué ciclo analizar? [1–{max_ciclos}]: ",
        minimo=1, maximo=max_ciclos
    )



def _encontrar_reversal(Vf: np.ndarray) -> int:
    """Detecta el índice del potencial de inversión (vertex) del CV.

    Suaviza la derivada de Vf con una ventana móvil de 5 puntos y busca
    el primer cambio de signo, que corresponde al momento en que el barrido
    invierte su dirección. Como fallback usa el índice de máximo desplazamiento
    respecto al potencial inicial.

    Nota: para CVs con muy pocos puntos (< 20), el suavizado con
    ventana de 5 podría desplazar el vertex en 1-2 índices. En la
    práctica los archivos Gamry tienen varios cientos de puntos.
    """
    dV = np.diff(Vf)
    ks = min(5, len(dV))
    dVs = np.convolve(dV, np.ones(ks) / ks, mode="same")
    sign = np.sign(dVs)
    for i in range(1, len(sign)):
        if sign[i] != 0 and sign[i - 1] != 0 and sign[i] != sign[i - 1]:
            return i
    return int(np.argmax(np.abs(Vf - Vf[0])))


def detectar_picos(df: pd.DataFrame, orden: int = 10) -> tuple:
    """Sección 7. Detecta los picos faradaicos anódico y catódico.

    Pico anódico (forward sweep):
        Busca el PRIMER máximo local en [_PICO_INICIO, _PICO_FIN] del semiciclo
        de ida. Usar el primero (y no el mayor) evita confundirlo con la
        corriente capacitiva que crece monotónicamente hacia el límite anódico.

    Pico catódico (return sweep):
        Busca el primer mínimo local SIGNIFICATIVO, definido como aquél cuya
        corriente es ≤ _PICO_UMBRAL × mínimo absoluto de la ventana. El umbral
        del 50 % descarta pequeños bumps de ruido o fondo capacitivo (profundidad
        < 50 % del pico faradaico) y selecciona el pico real sin importar si toda
        la corriente del retorno es negativa (caso típico a alta velocidad).
        Si no hay mínimos locales se usa el mínimo absoluto en [20 %, 80 %].

    Devuelve (Epa_V, Epc_V, idx_a, idx_c).
    """
    Vf  = df["Vf"].values
    Im  = df["Im"].values
    N   = len(df)
    rev = _encontrar_reversal(Vf)
    rev = max(3, min(rev, N - 4))

    # ── Pico anódico: primer máximo local en [10 %, 80 %] del semiciclo forward ──
    fwd_n = rev + 1
    f0 = max(int(fwd_n * _PICO_INICIO), 2)
    f1 = min(int(fwd_n * _PICO_FIN), fwd_n - 2)
    Im_f = Im[f0:f1]
    lm_f = argrelextrema(Im_f, np.greater, order=orden)[0]
    if len(lm_f) == 0:
        lm_f = argrelextrema(Im_f, np.greater, order=max(3, orden // 2))[0]
    idx_a = f0 + (lm_f[0] if len(lm_f) > 0 else int(np.argmax(Im_f)))

    # ── Pico catódico: primer mínimo local SIGNIFICATIVO en [10 %, 80 %] del return ──
    # "Significativo" = profundidad >= 50 % del mínimo absoluto en la ventana.
    # Esto descarta los pequeños bumps de ruido/fondo capacitivo (que son superficiales)
    # y selecciona el verdadero pico faradaico (que es profundo).
    # Si no hay mínimos locales, se usa el mínimo absoluto en [20 %, 80 %].
    ret_n = N - rev
    r0 = rev + max(int(ret_n * _PICO_INICIO), 2)
    r1 = rev + min(int(ret_n * _PICO_FIN), ret_n - 2)
    Im_r = Im[r0:r1]
    abs_min = Im_r.min()
    umbral  = abs_min * _PICO_UMBRAL

    lm_r = argrelextrema(Im_r, np.less, order=orden)[0]
    if len(lm_r) == 0:
        lm_r = argrelextrema(Im_r, np.less, order=max(3, orden // 2))[0]

    if len(lm_r) > 0:
        deep_lm = lm_r[Im_r[lm_r] <= umbral]
        if len(deep_lm) > 0:
            idx_c = r0 + deep_lm[0]
        else:
            r0c = rev + max(int(ret_n * (_PICO_INICIO + 0.10)), 2)
            r1c = rev + min(int(ret_n * _PICO_FIN), ret_n - 2)
            idx_c = r0c + int(np.argmin(Im[r0c:r1c]))
    else:
        r0c = rev + max(int(ret_n * 0.20), 2)
        r1c = rev + min(int(ret_n * 0.80), ret_n - 2)
        idx_c = r0c + int(np.argmin(Im[r0c:r1c]))

    Epa = float(df.loc[idx_a, "Vf"])
    Epc = float(df.loc[idx_c, "Vf"])
    return Epa, Epc, idx_a, idx_c



def _vf_graf(df: pd.DataFrame, offset: float) -> np.ndarray:
    return df["Vf"].values if offset == 0.0 else df["Vf"].values + offset



def graficar_cv_individuales(
    # Sección 8.1. Guarda un PNG por cada CV. NO abre ventanas.
    registros: list, ciclo: int, referencia: str,
    carpeta_out: str, offset: float = 0.0,
    conv=None, ylabel: str = None, suffix: str = "",
) -> None:
    # conv: función de conversión de corriente (Im en A → unidades del gráfico)
    # ylabel: etiqueta del eje Y con notación LaTeX
    # suffix: sufijo para el nombre del archivo (ej. "_dens" para densidad)
    if conv   is None: conv   = lambda i: i * 1e6
    if ylabel is None: ylabel = r"$i$ (µA)"
    for reg in registros:
        df = reg["curvas"].get(ciclo)
        if df is None:
            continue
        nombre_limpio = re.sub(r"[^\w\-.]", "_", reg["nombre"])
        V = _vf_graf(df, offset)

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(V, conv(df["Im"].values), color="steelblue", lw=1.5)
        ax.axhline(0, color="gray", lw=0.7, ls="--")
        ax.set_xlabel(f"Potencial (V vs. {referencia})")
        ax.set_ylabel(ylabel)
        ax.set_title(
            f"{reg['nombre']}  —  ν = {reg['nu'] * 1000:.6g} mV/s,  ciclo {ciclo}"
        )
        plt.tight_layout()
        fig.savefig(
            os.path.join(carpeta_out, f"cv_{nombre_limpio}_ciclo{ciclo}{suffix}.png"),
            dpi=150, bbox_inches="tight"
        )
        plt.close(fig)


def graficar_cv_combinados(
    # Sección 8.2. Superpone todos los CVs coloreados por velocidad de barrido
    # (gradiente viridis). Abre la ventana para que el usuario la revise.
    registros: list, ciclo: int, referencia: str,
    carpeta_out: str, offset: float = 0.0,
    conv=None, ylabel: str = None, suffix: str = "",
) -> None:
    if conv   is None: conv   = lambda i: i * 1e6
    if ylabel is None: ylabel = r"$i$ (µA)"
    fig, ax = plt.subplots(figsize=(14, 8))
    colores = cm.viridis(np.linspace(0, 0.92, len(registros)))

    for reg, color in zip(registros, colores):
        df = reg["curvas"].get(ciclo)
        if df is None:
            continue
        V = _vf_graf(df, offset)
        ax.plot(V, conv(df["Im"].values),
                color=color, lw=1.3, label=f"{reg['nu'] * 1000:.4g} mV/s")

    ax.axhline(0, color="gray", lw=0.7, ls="--")
    ax.set_xlabel(f"Potencial (V vs. {referencia})")
    ax.set_ylabel(ylabel)
    ax.set_title(f"Voltametrías cíclicas combinadas — ciclo {ciclo}")
    ax.legend(fontsize=7, ncol=2, loc="best")
    fig.savefig(
        os.path.join(carpeta_out, f"cv_combinados{suffix}.png"),
        dpi=150, bbox_inches="tight"
    )
    print()
    print(f"  📈 cv_combinados{suffix}.png guardado.")
    print()
    print("  → Revise el gráfico y cierre la ventana para continuar.")
    _maximizar_ventana(fig)
    _info_box(fig, "Voltametrías cíclicas combinadas.\n"
              "Revise las curvas y cierre esta ventana para continuar.")
    fig.subplots_adjust(top=0.88, bottom=0.08, left=0.07, right=0.98)
    plt.show(block=True)


def graficar_voltametrias(
    registros: list, ciclo: int, referencia: str,
    carpeta_out: str, offset: float = 0.0, A: float = None,
) -> None:
    """Sección 8. Pregunta el modo de corriente al usuario y genera los gráficos CV."""
    _sep("8. GRÁFICOS DE VOLTAMETRÍA 📈")
    print()
    print("  Modo de corriente para los gráficos:")
    print()
    print("    1) Corriente absoluta  (µA)")
    print("    2) Densidad de corriente  (µA/cm²)")
    print("    3) Ambos  (genera dos conjuntos de archivos)")
    print()
    while True:
        modo = input("  Elija el modo [1 | 2 | 3]: ").strip()
        if modo in ("1", "2", "3"):
            break
        print()
        print("  ⚠️  Opción inválida.")
        print()
    if modo in ("2", "3") and (A is None or A <= 0):
        print("  ⚠️  No se dispone del área — se usará corriente absoluta.")
        modo = "1"
    modos = []
    # Los modos almacenan: (clave, función conversión, etiqueta LaTeX, etiqueta consola, sufijo)
    if modo in ("1", "3"):
        modos.append(("abs",  lambda i: i * 1e6,     r"$i$ (µA)",           "corriente absoluta (µA)",    ""))
    if modo in ("2", "3"):
        modos.append(("dens", lambda i: i * 1e6 / A, r"$j$ (µA cm$^{-2}$)", "densidad de corriente (µA/cm²)", "_dens"))
    for _, conv, ylabel, label_consola, suffix in modos:
        print()
        print(f"  8.1  CVs individuales ({label_consola}) → guardando…")
        graficar_cv_individuales(registros, ciclo, referencia, carpeta_out, offset,
                                 conv=conv, ylabel=ylabel, suffix=suffix)
        print()
        print(f"  ✅ {len(registros)} CV(s) guardado(s).")
        print()
        print(f"  8.2  CV combinado ({label_consola}) → se abrirá en pantalla…")
        graficar_cv_combinados(registros, ciclo, referencia, carpeta_out, offset,
                               conv=conv, ylabel=ylabel, suffix=suffix)


class _CapturadorConDeshacer:
    """Capturador interactivo de 4 puntos de línea de base sobre un CV.

    Lógica de selección:
        P1, P2 → baseline anódica (snap restringido al semiciclo forward)
        P3, P4 → baseline catódica (snap restringido al semiciclo return)

    El snap usa distancia euclídea 2D normalizada por el rango de cada eje,
    lo que hace que el punto más cercano sea intuitivo independientemente
    de la escala relativa entre potencial y corriente.

    Atributos públicos:
        pts       : lista de (V, I_µA) de los puntos seleccionados
        completo  : True cuando se marcaron los 4 puntos y se confirmó
    """

    def __init__(self, ax: plt.Axes,
                 Vf_curva: np.ndarray,
                 I_curva:  np.ndarray,
                 n: int = 4,
                 rev: int = None):
        self.ax       = ax
        self.Vf       = Vf_curva
        self.I        = I_curva
        self.n        = n
        self._rev     = rev if rev is not None else len(Vf_curva) // 2
        self.pts: list       = []
        self._artistas: list = []
        self._finalizado     = False

        self._Vf_range = float(np.ptp(Vf_curva)) or 1.0
        self._Im_range = float(np.ptp(I_curva))  or 1.0

        self._cid = ax.figure.canvas.mpl_connect(
            "button_press_event", self._on_clic
        )
        self._crear_botones()
        self._actualizar_estado()

    def _crear_botones(self) -> None:
        fig = self.ax.figure
        fig.subplots_adjust(top=0.91, bottom=0.16, left=0.07, right=0.98)

        ax_undo = fig.add_axes([0.62, 0.03, 0.16, 0.07])
        self._btn_undo = Button(ax_undo, "↩  Deshacer",
                                color="#FFCDD2", hovercolor="#EF9A9A")
        self._btn_undo.label.set_fontsize(10)
        self._btn_undo.on_clicked(self._on_deshacer)

        ax_done = fig.add_axes([0.80, 0.03, 0.16, 0.07])
        self._btn_done = Button(ax_done, "✔  Finalizar",
                                color="#A5D6A7", hovercolor="#66BB6A")
        self._btn_done.label.set_fontsize(10)
        self._btn_done.on_clicked(self._on_finalizar)

        self._txt_estado = fig.text(
            0.5, 0.95, "",
            ha="center", va="top",
            fontsize=9.5,
            transform=fig.transFigure,
            bbox=dict(boxstyle="round,pad=0.4", fc="#F5F5F5",
                      ec="#BDBDBD", alpha=0.95),
            multialignment="center",
        )

    def _quitar_ultimo_punto(self) -> None:
        if not self.pts:
            return
        self.pts.pop()
        for _ in range(min(2, len(self._artistas))):
            self._artistas.pop().remove()

    def _on_deshacer(self, _) -> None:
        self._quitar_ultimo_punto()
        self._actualizar_estado()
        self.ax.figure.canvas.draw_idle()

    def _on_finalizar(self, _) -> None:
        if len(self.pts) < self.n:
            self._txt_estado.set_text(
                f"⚠  Faltan {self.n - len(self.pts)} punto(s).  "
                "Continúe seleccionando y presione ✔ Finalizar."
            )
            self._txt_estado.set_color("#C62828")
            self.ax.figure.canvas.draw_idle()
            return
        self._finalizado = True
        plt.close(self.ax.figure)

    def _snap(self, x_clic: float, y_clic: float) -> tuple:
        num = len(self.pts) + 1
        if num <= 2:
            Vf_b = self.Vf[:self._rev + 1]
            I_b  = self.I[:self._rev + 1]
        else:
            Vf_b = self.Vf[self._rev:]
            I_b  = self.I[self._rev:]
        dV  = (Vf_b - x_clic) / self._Vf_range
        dI  = (I_b  - y_clic) / self._Im_range
        idx = int(np.argmin(dV**2 + dI**2))
        return float(Vf_b[idx]), float(I_b[idx])

    def _agregar_punto(self, V_snap: float, I_snap: float) -> None:
        self.pts.append((V_snap, I_snap))
        num   = len(self.pts)
        color = _COL_A if num <= 2 else _COL_C
        linea, = self.ax.plot(V_snap, I_snap, "o",
                              color=color, ms=10, zorder=7,
                              markeredgecolor="white", markeredgewidth=1.5)
        rama = "ano." if num <= 2 else "cat."
        anot = self.ax.annotate(
            f"P{num} ({rama})", xy=(V_snap, I_snap),
            xytext=(9, 6), textcoords="offset points",
            fontsize=8, color=color, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", fc="white",
                      alpha=0.85, ec=color, lw=1.2),
        )
        self._artistas.extend([linea, anot])

    def _on_clic(self, evento) -> None:
        if evento.inaxes is not self.ax:
            return
        if len(self.pts) >= self.n or self._finalizado:
            return
        V_snap, I_snap = self._snap(evento.xdata, evento.ydata)
        self._agregar_punto(V_snap, I_snap)
        self._actualizar_estado()
        self.ax.figure.canvas.draw_idle()

    def _actualizar_estado(self) -> None:
        n = len(self.pts)

        if n == 0:
            instruccion = (
                "Seleccione 4 puntos de línea de base sobre el CV\n"
                "P1, P2  →  ANÓDICA (naranja), fuera del pico     "
                "P3, P4  →  CATÓDICA (azul), fuera del pico"
            )
            color = "#212121"
        elif n < 2:
            instruccion = (
                f"Punto {n+1} de 4  —  Clic en la rama ANÓDICA  (P1, P2)\n"
                f"El snap se restringe a la rama naranja  ·  "
                f"← Deshacer si se equivoca"
            )
            color = _COL_A
        elif n == 2:
            instruccion = (
                "P1, P2 anódico  ✔\n"
                "Ahora P3 en la rama CATÓDICA (azul), fuera del pico"
            )
            color = _COL_C
        elif n == 3:
            instruccion = (
                "P1, P2 anódico  ✔     P3 catódico  ✔\n"
                "Falta P4  →  clic en la rama CATÓDICA (azul), fuera del pico"
            )
            color = _COL_C
        else:
            instruccion = (
                "✔  4/4 puntos seleccionados\n"
                "Revise las marcas y presione  ✔ Finalizar  para confirmar"
            )
            color = "#1B5E20"

        self._txt_estado.set_text(instruccion)
        self._txt_estado.set_color(color)

    @property
    def completo(self) -> bool:
        return len(self.pts) >= self.n and self._finalizado

    def desconectar(self) -> None:
        self.ax.figure.canvas.mpl_disconnect(self._cid)



def corregir_baseline(
    # Secciones 9–10. Ventana interactiva de selección de línea de base.
    #
    # Flujo:
    #   1. Muestra el CV con las dos ramas coloreadas.
    #   2. El usuario selecciona P1–P4 con snap-to-curve.
    #   3. Se calcula la corriente de pico corregida por baseline.
    #   4. Se muestra la ventana de revisión con 3 opciones:
    #      a) Volver a seleccionar baseline (→ lanza __REPETIR__ para reiniciar)
    #      b) Corregir picos manualmente (→ abre _corregir_picos_manual)
    #      c) Continuar (→ acepta y devuelve resultados)
    #
    # Devuelve (ipa_A, ipc_A, Epa_V, Epc_V).

    df: pd.DataFrame,
    nombre: str,
    referencia: str,
    carpeta_out: str,
    offset: float = 0.0,
) -> tuple:
    V    = _vf_graf(df, offset)
    I_uA = df["Im"].values * 1e6

    plt.close("all")
    rev = _encontrar_reversal(df["Vf"].values)
    rev = max(1, min(rev, len(df) - 2))

    fig, ax = plt.subplots(figsize=(14, 8))

    ax.plot(V[:rev+1],  I_uA[:rev+1],  color="#E65100", lw=1.8, zorder=3,
            label="Rama anódica (forward) — P1, P2")
    ax.plot(V[rev:],    I_uA[rev:],    color="#1565C0", lw=1.8, zorder=3,
            label="Rama catódica (backward) — P3, P4")
    ax.axhline(0, color="gray", lw=0.7, ls="--", zorder=1)
    ax.legend(fontsize=8, loc="upper right")
    ax.set_xlabel(f"Potencial (V vs. {referencia})", fontsize=10)
    ax.set_ylabel(r"$i$ (µA)", fontsize=10)
    ax.set_title(nombre, fontsize=10, fontweight="bold", pad=8)

    _maximizar_ventana(fig)
    cap = _CapturadorConDeshacer(ax, Vf_curva=V, I_curva=I_uA, n=4, rev=rev)

    print()
    print(f"  Seleccionando línea de base: {nombre}")
    plt.show(block=True)

    if not cap.completo:
        raise RuntimeError(
            f"Selección incompleta en '{nombre}' ({len(cap.pts)}/4 puntos)."
        )
    cap.desconectar()
    print(f"  ✔  Línea de base completada: {nombre}")

    pts = cap.pts

    m_a, b_a = np.polyfit([pts[0][0], pts[1][0]], [pts[0][1], pts[1][1]], 1)
    m_c, b_c = np.polyfit([pts[2][0], pts[3][0]], [pts[2][1], pts[3][1]], 1)

    Epa_orig, Epc_orig, idx_a, idx_c = detectar_picos(df)
    Epa = Epa_orig + offset
    Epc = Epc_orig + offset

    # ── Ventana de revisión con posibilidad de corregir picos manualmente ──────
    while True:
        Ic_uA = float(df.loc[idx_c, "Im"]) * 1e6
        Ia_uA = float(df.loc[idx_a, "Im"]) * 1e6

        ipc_uA = Ic_uA - (m_c * Epc + b_c)
        ipa_uA = Ia_uA - (m_a * Epa + b_a)

        V_lin = np.linspace(V.min(), V.max(), 500)
        fig2, ax2 = plt.subplots(figsize=(14, 8))
        ax2.plot(V[:rev+1], I_uA[:rev+1], color="#E65100", lw=1.5,
                 label="Rama anódica (forward)")
        ax2.plot(V[rev:],   I_uA[rev:],   color="#1565C0", lw=1.5,
                 label="Rama catódica (backward)")
        ax2.plot(V_lin, m_a * V_lin + b_a, "--", color=_COL_A, lw=1.3,
                 label="Línea de base anódica")
        ax2.plot(V_lin, m_c * V_lin + b_c, "--", color=_COL_C, lw=1.3,
                 label="Línea de base catódica")
        for i, (pv, pi) in enumerate(pts):
            col = _COL_A if i < 2 else _COL_C
            ax2.plot(pv, pi, "s", color=col, ms=9, zorder=6,
                     markeredgecolor="white", markeredgewidth=1.2)
        mrkA, = ax2.plot(Epa, Ia_uA, "^", color=_COL_A, ms=14, zorder=7,
                 label=f"ip,a = {ipa_uA:.4f} µA  (Ep,a = {Epa:.4f} V)")
        mrkC, = ax2.plot(Epc, Ic_uA, "v", color=_COL_C, ms=14, zorder=7,
                 label=f"ip,c = {ipc_uA:.4f} µA  (Ep,c = {Epc:.4f} V)")
        ax2.axhline(0, color="gray", lw=0.7, ls="--")
        ax2.set_xlabel(f"Potencial (V vs. {referencia})", fontsize=10)
        ax2.set_ylabel(r"$i$ (µA)", fontsize=10)
        ax2.set_title(f"Corrección de baseline — {nombre}", fontsize=10)
        ax2.legend(fontsize=8)

        nombre_limpio = re.sub(r"[^\w\-.]", "_", nombre)
        fig2.savefig(
            os.path.join(carpeta_out, f"baseline_{nombre_limpio}.png"),
            dpi=150, bbox_inches="tight"
        )

        fig2.subplots_adjust(top=0.88, bottom=0.18, left=0.07, right=0.98)
        _decision = {"accion": None}

        # Tres botones: Volver a seleccionar | Corregir picos | Continuar
        ax_rep  = fig2.add_axes([0.37, 0.04, 0.18, 0.09])
        ax_peak = fig2.add_axes([0.57, 0.04, 0.18, 0.09])
        ax_ok   = fig2.add_axes([0.77, 0.04, 0.18, 0.09])

        btn_rep  = Button(ax_rep,  "↩  Volver a seleccionar la línea de base",
                          color="#FFCDD2", hovercolor="#E57373")
        btn_peak = Button(ax_peak, "✎  Corregir máximo y/o mínimo",
                          color="#FFF9C4", hovercolor="#F9A825")
        btn_ok   = Button(ax_ok,   "✔  Continuar  ▶",
                          color="#C8E6C9", hovercolor="#66BB6A")
        for b in (btn_rep, btn_peak, btn_ok):
            b.label.set_fontsize(9)

        _info_box(fig2,
                  "Corrección de línea de base aplicada.\n"
                  "Verifique que ▲ (máximo anódico) y ▼ (mínimo catódico) estén bien posicionados.\n"
                  "  ✎ Corregir máximo y/o mínimo  →  para ajustar los picos manualmente\n"
                  "  ↩ Volver a seleccionar la línea de base  →  para repetir la selección de P1–P4",
                  fc="#FFF9C4", ec="#F9A825")

        def _on_rep(_):   _decision["accion"] = "repetir";  plt.close(fig2)
        def _on_peak(_):  _decision["accion"] = "picos";    plt.close(fig2)
        def _on_ok(_):    _decision["accion"] = "ok";       plt.close(fig2)

        btn_rep.on_clicked(_on_rep)
        btn_peak.on_clicked(_on_peak)
        btn_ok.on_clicked(_on_ok)

        _maximizar_ventana(fig2)
        plt.show(block=True)

        accion = _decision["accion"]

        if accion == "repetir":
            raise _RepetirSeleccion

        if accion == "picos":
            # ── Corrección manual de picos ─────────────────────────────────
            idx_a, idx_c = _corregir_picos_manual(
                df, V, I_uA, rev, Epa, Epc, referencia, offset
            )
            Epa = float(df.loc[idx_a, "Vf"]) + offset
            Epc = float(df.loc[idx_c, "Vf"]) + offset
            continue   # volver a mostrar la ventana de revisión con los nuevos picos

        break   # accion == "ok"

    return ipa_uA * 1e-6, ipc_uA * 1e-6, Epa, Epc


def _corregir_picos_manual(
    df: pd.DataFrame,
    V: np.ndarray,
    I_uA: np.ndarray,
    rev: int,
    Epa_auto: float,
    Epc_auto: float,
    referencia: str,
    offset: float,
) -> tuple:
    Vf_arr = df["Vf"].values
    Im_arr = df["Im"].values
    Vf_range = float(np.ptp(V)) or 1.0
    Im_range = float(np.ptp(I_uA)) or 1.0

    # Índices automáticos de partida
    idx_a = int(np.argmin(np.abs(Vf_arr - (Epa_auto - offset))))
    idx_c = int(np.argmin(np.abs(Vf_arr - (Epc_auto - offset))))

    fig, ax = plt.subplots(figsize=(14, 8))
    ax.plot(V[:rev+1], I_uA[:rev+1], color="#E65100", lw=1.8, zorder=3,
            label="Rama anódica (forward)")
    ax.plot(V[rev:],   I_uA[rev:],   color="#1565C0", lw=1.8, zorder=3,
            label="Rama catódica (backward)")
    ax.axhline(0, color="gray", lw=0.7, ls="--", zorder=1)

    # Marcadores activos (se actualizan con cada clic)
    mrkA, = ax.plot(V[idx_a], I_uA[idx_a], "^", color=_COL_A, ms=14, zorder=8,
                    markeredgecolor="white", markeredgewidth=1.5,
                    label=f"Ep,a = {V[idx_a]:.4f} V")
    mrkC, = ax.plot(V[idx_c], I_uA[idx_c], "v", color=_COL_C, ms=14, zorder=8,
                    markeredgecolor="white", markeredgewidth=1.5,
                    label=f"Ep,c = {V[idx_c]:.4f} V")
    ax.legend(fontsize=8, loc="upper right")
    ax.set_xlabel(f"Potencial (V vs. {referencia})", fontsize=10)
    ax.set_ylabel(r"$i$ (µA)", fontsize=10)
    ax.set_title("Corrección de picos  —  clic en la rama naranja para mover ▲, en la azul para mover ▼",
                 fontsize=10, fontweight="bold")

    txt = fig.text(0.5, 0.95,
                   "Los marcadores ▲ y ▼ muestran la posición actual de los picos.\n"
                   "Clic en la rama NARANJA  →  mueve el máximo anódico (▲)\n"
                   "Clic en la rama AZUL  →  mueve el mínimo catódico (▼)  ·  ✔ Confirmar para aceptar",
                   ha="center", va="top", fontsize=9.5,
                   transform=fig.transFigure,
                   bbox=dict(boxstyle="round,pad=0.4", fc="#F5F5F5",
                             ec="#BDBDBD", alpha=0.95),
                   multialignment="center")

    fig.subplots_adjust(top=0.91, bottom=0.16, left=0.07, right=0.98)
    ax_confirm = fig.add_axes([0.78, 0.03, 0.18, 0.07])
    btn_confirm = Button(ax_confirm, "✔  Confirmar", color="#A5D6A7", hovercolor="#66BB6A")
    btn_confirm.label.set_fontsize(9)

    estado = {"listo": False}

    def _snap_branch(xc, yc, branch_slice):
        Vf_b = Vf_arr[branch_slice]
        Im_b = Im_arr[branch_slice] * 1e6
        dV   = (Vf_b - (xc - offset)) / Vf_range
        dI   = (Im_b - yc) / Im_range
        return branch_slice.start + int(np.argmin(dV**2 + dI**2))

    def _actualizar_leyenda():
        mrkA.set_label(f"Ep,a = {V[idx_a]:.4f} V")
        mrkC.set_label(f"Ep,c = {V[idx_c]:.4f} V")
        ax.legend(fontsize=8, loc="upper right")

    def _on_clic(ev):
        nonlocal idx_a, idx_c
        if ev.inaxes is not ax or estado["listo"]:
            return
        xc, yc = ev.xdata, ev.ydata
        # Determine which branch was clicked: forward (idx ≤ rev) or return (idx > rev)
        # Snap to each branch and pick the one with smaller 2D distance
        fwd_slice = slice(0, rev + 1)
        ret_slice  = slice(rev, len(Vf_arr))
        i_fwd = _snap_branch(xc, yc, fwd_slice)
        i_ret  = _snap_branch(xc, yc, ret_slice)
        dV_fwd = (Vf_arr[i_fwd] - (xc - offset)) / Vf_range
        dI_fwd = (Im_arr[i_fwd] * 1e6 - yc) / Im_range
        dV_ret  = (Vf_arr[i_ret]  - (xc - offset)) / Vf_range
        dI_ret  = (Im_arr[i_ret]  * 1e6 - yc) / Im_range
        dist_fwd = dV_fwd**2 + dI_fwd**2
        dist_ret  = dV_ret**2  + dI_ret**2

        if dist_fwd <= dist_ret:
            # Clic en rama anódica → mueve el máximo
            idx_a = i_fwd
            mrkA.set_xdata([V[idx_a]])
            mrkA.set_ydata([I_uA[idx_a]])
        else:
            # Clic en rama catódica → mueve el mínimo
            idx_c = i_ret
            mrkC.set_xdata([V[idx_c]])
            mrkC.set_ydata([I_uA[idx_c]])

        _actualizar_leyenda()
        fig.canvas.draw_idle()

    def _on_confirm(_):
        estado["listo"] = True
        plt.close(fig)

    cid = fig.canvas.mpl_connect("button_press_event", _on_clic)
    btn_confirm.on_clicked(_on_confirm)

    _maximizar_ventana(fig)
    plt.show(block=True)
    fig.canvas.mpl_disconnect(cid)

    return idx_a, idx_c


def procesar_baselines(
    # Secciones 9–10. Itera sobre todos los registros llamando a corregir_baseline.
    # Captura __REPETIR__ para permitir re-selección sin interrumpir el bucle.
    # Devuelve dict con arrays: nu, nu_sqrt, ipa, ipc, Epa, Epc.
    registros: list, ciclo: int, referencia: str,
    carpeta_out: str, offset: float = 0.0,
) -> dict:
    _sep("9–10. SELECCIÓN DE BASELINE Y CORRECCIÓN DE CORRIENTE 📍")
    print()
    print("  Para cada CV: seleccione 4 puntos sobre la curva y presione ✔ Finalizar.")

    nu_l, ipa_l, ipc_l, Epa_l, Epc_l = [], [], [], [], []

    total = len(registros)
    for n_reg, reg in enumerate(registros, 1):
        print()
        print(f"  [{n_reg}/{total}]  {reg['nombre']}")
        df = reg["curvas"].get(ciclo)
        if df is None:
            print(f"  ⚠️  Ciclo {ciclo} no disponible en '{reg['nombre']}'.")
            continue

        exito = False
        while not exito:
            try:
                ipa, ipc, Epa, Epc = corregir_baseline(
                    df, reg["nombre"], referencia, carpeta_out, offset
                )
                exito = True
            except _RepetirSeleccion:
                print(f"  🔄  Repitiendo selección para '{reg['nombre']}'…")
                continue
            except RuntimeError as exc:
                print(f"  ⚠️  {exc}")
                rep = input("  ¿Repetir selección? [s/n]: ").strip().lower()
                if rep != "s":
                    print(f"  Omitiendo '{reg['nombre']}'.")
                    break

        if not exito:
            continue

        nu_l.append(reg["nu"])
        ipa_l.append(ipa)
        ipc_l.append(ipc)
        Epa_l.append(Epa)
        Epc_l.append(Epc)

    if len(nu_l) < 2:
        raise RuntimeError("Se necesitan al menos 2 archivos procesados.")

    nu = np.array(nu_l)
    return {
        "nu":      nu,
        "nu_sqrt": np.sqrt(nu),
        "ipa":     np.array(ipa_l),
        "ipc":     np.array(ipc_l),
        "Epa":     np.array(Epa_l),
        "Epc":     np.array(Epc_l),
    }



def _K_randles(n: int, A: float, C: float, T: float) -> float:
    """Constante de proporcionalidad de Randles–Ševčík para sistema reversible.

        ip = K · √ν    →    K = 0.4463 · n · F · A · C · √(nF/RT)

    0.4463 es el factor numérico para una onda de difusión plana semi-infinita.
    Unidades de K: A / (V/s)^(1/2)   [con A en cm², C en mol/cm³, T en K]
    """
    return 0.4463 * n * F * A * C * np.sqrt(n * F / (R * T))


def _elegir_indices(nu_arr: np.ndarray, desc: str,
                    delta_Ep_arr: np.ndarray = None) -> np.ndarray:
    """Muestra la lista de velocidades y pide los índices a usar en el ajuste.

    Formatos aceptados (combinables con comas):
        ENTER       → todos los puntos
        0-4         → rango continuo del índice 0 al 4 inclusive
        0-3,5-7     → múltiples rangos (omite un outlier, por ejemplo)
        0,2,4       → índices sueltos

    Se puede repetir la selección tantas veces como se quiera.
    """
    while True:
        print(f"\n  Velocidades disponibles ({desc}):")
        print()
        max_mV = max(len(f"{nu*1000:.4g}") for nu in nu_arr)
        max_Vs = max(len(f"{nu:.4g}") for nu in nu_arr)
        for i, nu in enumerate(nu_arr):
            dEp_str = ""
            if delta_Ep_arr is not None and i < len(delta_Ep_arr):
                dEp_str = f"   ΔEp = {delta_Ep_arr[i]*1000:.1f} mV"
            nu_mV = f"{nu*1000:.4g} mV/s"
            nu_Vs = f"({nu:.4g} V/s)"
            print(f"    [{i}]  {nu_mV:<{max_mV+5}} {nu_Vs:<{max_Vs+3}}{dEp_str}")
        print()
        print("  Formatos: ENTER = todos  ·  '0-4' = rango  ·  '0-3,5-7' = rangos múltiples  ·  '0,2,4' = sueltos")
        entrada = input("  > ").strip()
        if entrada == "":
            return np.arange(len(nu_arr))
        indices = set()
        valido  = True
        for parte in entrada.split(","):
            parte = parte.strip()
            m = re.fullmatch(r"(\d+)-(\d+)", parte)
            if m:
                a, b = int(m.group(1)), int(m.group(2))
                if 0 <= a <= b < len(nu_arr):
                    indices.update(range(a, b + 1))
                else:
                    valido = False; break
            elif re.fullmatch(r"\d+", parte):
                k = int(parte)
                if 0 <= k < len(nu_arr):
                    indices.add(k)
                else:
                    valido = False; break
            else:
                valido = False; break
        if valido and indices:
            idx = np.array(sorted(indices))
            print(f"  ✅ Usando {len(idx)} velocidad(es): índices {list(idx)}")
            return idx
        print()
        print("  ⚠️  Formato inválido. Ejemplos: '0-4'  ·  '0-3,5-7'  ·  '0,2,5'")
        print()


def calcular_randles_sevcik(
    # Sección 11. Análisis Randles–Ševčík: ajuste lineal de ip vs √ν.
    # El usuario elige el rango de velocidades (región reversible, ΔEp bajo).
    # Devuelve (Do, Dr) en cm²/s.
    datos: dict, params: dict, carpeta_out: str
) -> tuple:
    _sep("11. ANÁLISIS RANDLES–ŠEVČÍK 📈")
    nu    = datos["nu"]
    nu_sq = datos["nu_sqrt"]
    ipa   = datos["ipa"]
    ipc   = datos["ipc"]
    n, A, C, T = params["n"], params["A"], params["C"], params["T"]
    K = _K_randles(n, A, C, T)

    while True:
        delta_Ep_datos = np.abs(datos["Epa"] - datos["Epc"])
        idx  = _elegir_indices(nu, "Randles–Ševčík", delta_Ep_arr=delta_Ep_datos)
        nu_s = nu_sq[idx]

        pend_a, int_a, r_a, _, _ = linregress(nu_s, ipa[idx])
        pend_c, int_c, r_c, _, _ = linregress(nu_s, np.abs(ipc[idx]))

        Do = (pend_a / K) ** 2
        Dr = (pend_c / K) ** 2

        if Do <= 0 or np.isnan(Do):
            if pend_a < 0:
                Do = (abs(pend_a) / K) ** 2
                print("  ⚠️  Pendiente anódica negativa — se usó valor absoluto para Dₒ.")
            else:
                raise RuntimeError("No se pudo calcular Dₒ. Verifique los datos de baseline.")
        if Dr <= 0 or np.isnan(Dr):
            if pend_c < 0:
                Dr = (abs(pend_c) / K) ** 2
                print("  ⚠️  Pendiente catódica negativa — se usó valor absoluto para Dᵣ.")
            else:
                raise RuntimeError("No se pudo calcular Dᵣ. Verifique los datos de baseline.")

        print()
        print(f"  Dₒ = {Do:.2e} cm²/s   (R² = {r_a**2:.4f})")
        print(f"  Dᵣ = {Dr:.2e} cm²/s   (R² = {r_c**2:.4f})")
        for D_val, lbl in [(Do, "Dₒ"), (Dr, "Dᵣ")]:
            if D_val > 1e-4 or D_val < 1e-8:
                print(f"  ⚠️  {lbl} fuera del rango típico (10⁻⁸–10⁻⁴ cm²/s) — revisar baseline.")

        mask_excl = np.ones(len(nu), dtype=bool)
        mask_excl[idx] = False
        x_fit = np.linspace(nu_s.min(), nu_s.max(), 300)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
        fig.suptitle("Análisis Randles–Ševčík", fontsize=13, fontweight="bold")

        etiq_D = [r"$D_{\mathrm{O}}$", r"$D_{\mathrm{R}}$"]
        for ax, ip_sel, ip_excl, pend, inte, r, D, titulo, color, lbl_D in [
            (ax1, ipa[idx],          ipa[mask_excl],
             pend_a, int_a, r_a, Do, r"$i_{p,a}$ (A) vs $\sqrt{\nu}$",  "steelblue", etiq_D[0]),
            (ax2, np.abs(ipc[idx]),  np.abs(ipc[mask_excl]),
             pend_c, int_c, r_c, Dr, r"$|i_{p,c}|$ (A) vs $\sqrt{\nu}$", "tomato",    etiq_D[1]),
        ]:
            # Graficamos ip en A (unidades del Sistema Internacional usadas en Randles–Ševčík).
            # El eje Y se formatea en notación científica con ScalarFormatter.
            ax.scatter(nu_s, ip_sel, color=color, s=70, zorder=5,
                       label="Usados")
            if mask_excl.any():
                ax.scatter(nu_sq[mask_excl], ip_excl,
                           color="gray", s=50, alpha=0.5, zorder=4, label="No usados")
            ax.plot(
                x_fit, pend * x_fit + inte, "k--", lw=1.6,
                label=(f"y = {pend:.4e}x + {inte:.4e}\n"
                       f"R² = {r**2:.6f}\n{lbl_D} = {D:.4e} cm²/s")
            )
            _sci_fmt_ax(ax)
            ax.set_xlabel(r"$\sqrt{\nu}$ ((V s$^{-1}$)$^{1/2}$)")
            ax.set_ylabel(r"$i_p$ (A)")
            ax.set_title(titulo)
            ax.legend(fontsize=8)

        fig.savefig(os.path.join(carpeta_out, "randles_sevcik.png"),
                    dpi=150, bbox_inches="tight")
        fig.subplots_adjust(top=0.88, bottom=0.16, left=0.07, right=0.97, wspace=0.28)

        # Botón "↩ Repetir selección" — permite cambiar el rango de ajuste sin
        # salir del gráfico. Al pulsarlo se señaliza y se cierra la ventana;
        # el bucle exterior llama de nuevo a _elegir_indices.
        _decision_rs = {"repetir": False}

        ax_rep_rs = fig.add_axes([0.38, 0.03, 0.24, 0.07])
        ax_ok_rs  = fig.add_axes([0.64, 0.03, 0.20, 0.07])
        btn_rep_rs = Button(ax_rep_rs, "↩  Repetir selección",
                            color="#FFCDD2", hovercolor="#E57373")
        btn_ok_rs  = Button(ax_ok_rs,  "✔  Continuar  ▶",
                            color="#C8E6C9", hovercolor="#66BB6A")
        btn_rep_rs.label.set_fontsize(9)
        btn_ok_rs.label.set_fontsize(9)

        _info_box(fig,
                  r"Análisis Randles–Ševčík: $i_p$ (A) vs $\sqrt{\nu}$."
                  "\nRevise la linealidad. Use ↩ Repetir selección para cambiar el rango de ajuste.")

        def _on_rep_rs(_):  _decision_rs["repetir"] = True;  plt.close(fig)
        def _on_ok_rs(_):   plt.close(fig)
        btn_rep_rs.on_clicked(_on_rep_rs)
        btn_ok_rs.on_clicked(_on_ok_rs)

        _maximizar_ventana(fig)
        plt.show(block=True)
        plt.close(fig)
        print()
        print("  📈 randles_sevcik.png guardado.")

        if not _decision_rs["repetir"]:
            break
    return Do, Dr



def calcular_separacion_picos(datos: dict) -> np.ndarray:
    """Sección 12. Calcula y muestra ΔEp = |Epa − Epc| para cada velocidad.

    Devuelve array de ΔEp en V.
    """
    _sep("12. SEPARACIÓN DE PICOS")
    print()
    delta_Ep = np.abs(datos["Epa"] - datos["Epc"])
    max_mV = max(len(f"{nu*1000:.4g}") for nu in datos["nu"])
    max_Vs = max(len(f"{nu:.4g}") for nu in datos["nu"])
    for nu, dep in zip(datos["nu"], delta_Ep):
        nu_mV = f"{nu*1000:.4g} mV/s"
        nu_Vs = f"({nu:.4g} V/s)"
        print(f"  ν = {nu_mV:<{max_mV+5}} {nu_Vs:<{max_Vs+7}}  ΔEp = {dep*1000:.2f} mV")
    print()
    return delta_Ep



def calcular_psi(delta_Ep: np.ndarray, n: int) -> np.ndarray:
    """Sección 13. Parámetro adimensional de Nicholson Ψ.

    Fórmula de Lavagnini & Magno (Electroanalysis 2004, 16(6), 505):
        Ψ = (−0.6288 + 0.0021·X) / (1 − 0.017·X)
        X = n · |ΔEp|  (en mV)

    Nota sobre el coeficiente: el valor correcto es 0.0021 (no 0.021 como
    aparece en algunos trabajos, que es un error tipográfico histórico).

    Dominio de validez: X ∈ (~60, ~299) mV → región cuasi-reversible.
    Fuera del dominio (Ψ ≤ 0 o denominador ≈ 0) se devuelve NaN.
    """
    X = n * np.abs(np.asarray(delta_Ep, dtype=float)) * 1000.0

    num = -0.6288 + 0.0021 * X
    den =  1.0    - 0.017  * X

    with np.errstate(divide="ignore", invalid="ignore"):
        psi = np.where(np.abs(den) > 1e-9, num / den, np.nan)

    # Filtro de dominio explícito: Ψ solo es válido en la región cuasi-reversible.
    # Rango conservador: Nicholson (1965) define [60, 212] mV.
    # Lavagnini & Magno (2004) lo extienden hasta ~299 mV, pero los valores entre
    # 212 y 299 mV corresponden a sistemas muy irreversibles donde la precisión
    # de la parametrización disminuye. Se usa el rango de Nicholson por defecto.
    # Sin este filtro, X ligeramente > 58.82 mV (la singularidad) produce Ψ
    # espúreos de hasta ~28 000 que pasan el filtro psi>0.
    psi = np.where((X >= 60.0) & (X <= 212.0), psi, np.nan)
    psi = np.where(psi > 0, psi, np.nan)

    return psi


def calcular_eje_x_nicholson(
    # Calcula el eje X del gráfico de Nicholson: (πnFDν/RT)^(-1/2)
    # Unidades: s^(1/2) cm^(-1/2)
    # D debe ser el promedio de Do y Dr en cm²/s.
    nu: np.ndarray, n: int, D: float, T: float
) -> np.ndarray:
    return 1.0 / np.sqrt(np.pi * n * F * D * nu / (R * T))



def calcular_k0(
    # Sección 14. Calcula la constante cinética heterogénea k⁰ (cm/s).
    # Ajuste lineal de Ψ vs (πnFDν/RT)^(-1/2). La pendiente del ajuste es k⁰.
    # Solo se usan los puntos dentro del dominio de Nicholson (Ψ > 0).
    datos: dict,
    delta_Ep: np.ndarray,
    Do: float,
    Dr: float,
    params: dict,
    carpeta_out: str,
) -> float:
    _sep("14. CÁLCULO DE k⁰")
    n, T  = params["n"], params["T"]
    nu    = datos["nu"]
    # D_avg es el promedio de Dₒ y Dᵣ. El método de Nicholson asume Do ≈ Dr;
    # si difieren mucho, k⁰ tendrá mayor incertidumbre (ver Nicholson 1965).
    D_avg = (Do + Dr) / 2.0

    psi    = calcular_psi(delta_Ep, n)
    x_nich = calcular_eje_x_nicholson(nu, n, D_avg, T)

    validos = np.isfinite(psi) & np.isfinite(x_nich)
    n_inv   = int(np.sum(~validos))
    if n_inv > 0:
        print()
        print(f"  ⚠️  {n_inv} velocidad(es) fuera del dominio de Nicholson (Ψ no definido):")
        for nu_i, dEp_i in zip(nu[~validos], delta_Ep[~validos] * 1000):
            print(f"       ν = {nu_i * 1000:.4g} mV/s   ΔEp = {dEp_i:.1f} mV")
        print()

    nu_v  = nu[validos]
    psi_v = psi[validos]
    x_v   = x_nich[validos]

    while True:
        dEp_v   = delta_Ep[validos]
        idx     = _elegir_indices(nu_v, "Nicholson (k⁰)", delta_Ep_arr=dEp_v)
        psi_sel = psi_v[idx]
        x_sel   = x_v[idx]

        pend, inter, r, _, _ = linregress(x_sel, psi_sel)
        k0 = float(pend)
        r2 = float(r ** 2)
        print()
        print(f"  k⁰ = {k0:.2e} cm/s  (R² = {r2:.4f})")

        mask_excl = np.ones(len(nu_v), dtype=bool)
        mask_excl[idx] = False
        x_fit = np.linspace(x_sel.min(), x_sel.max(), 300)

        fig, ax = plt.subplots(figsize=(12, 8))
        if mask_excl.any():
            ax.scatter(x_v[mask_excl], psi_v[mask_excl],
                       color="gray", s=55, alpha=0.55, zorder=4, label="No usados")
        ax.scatter(x_sel, psi_sel, color="mediumpurple", s=75, zorder=5,
                   label="Usados en ajuste")
        ax.plot(
            x_fit, pend * x_fit + inter, "k--", lw=1.8,
            label=(
                f"Pendiente = {pend:.4e}  |  "
                f"R² = {r2:.6f}  |  "
                f"k⁰ = {k0:.4e} cm/s"
            )
        )
        ax.set_xlabel(r"$(\pi n F D \nu / R T)^{-1/2}$ (s$^{1/2}$ cm$^{-1/2}$)")
        ax.set_ylabel(r"$\Psi$ — Parámetro adimensional de Nicholson")
        ax.set_title("Método de Nicholson — k⁰")
        ax.legend(fontsize=8)
        fig.savefig(os.path.join(carpeta_out, "nicholson.png"),
                    dpi=150, bbox_inches="tight")
        fig.subplots_adjust(top=0.88, bottom=0.16, left=0.09, right=0.97)

        _decision_ni = {"repetir": False}

        ax_rep_ni = fig.add_axes([0.38, 0.03, 0.24, 0.07])
        ax_ok_ni  = fig.add_axes([0.64, 0.03, 0.20, 0.07])
        btn_rep_ni = Button(ax_rep_ni, "↩  Repetir selección",
                            color="#FFCDD2", hovercolor="#E57373")
        btn_ok_ni  = Button(ax_ok_ni,  "✔  Continuar  ▶",
                            color="#C8E6C9", hovercolor="#66BB6A")
        btn_rep_ni.label.set_fontsize(9)
        btn_ok_ni.label.set_fontsize(9)

        _info_box(fig,
                  r"Método de Nicholson: $\Psi$ vs $(\pi nFD\nu/RT)^{-1/2}$."
                  "\nRevise la linealidad. Use ↩ Repetir selección para cambiar el rango de ajuste.")

        def _on_rep_ni(_):  _decision_ni["repetir"] = True;  plt.close(fig)
        def _on_ok_ni(_):   plt.close(fig)
        btn_rep_ni.on_clicked(_on_rep_ni)
        btn_ok_ni.on_clicked(_on_ok_ni)

        _maximizar_ventana(fig)
        plt.show(block=True)
        plt.close(fig)
        print()
        print("  📈 nicholson.png guardado.")

        if not _decision_ni["repetir"]:
            break
    return k0



def _guardar_tabla(
    datos: dict,
    delta_Ep: np.ndarray,
    Do: float,
    Dr: float,
    k0: float,
    params: dict,
    carpeta_out: str,
    fmt: str = "xlsx",
) -> None:
    _sep("15. RESULTADOS FINALES 💾")
    print()
    n, T  = params["n"], params["T"]
    nu    = datos["nu"]
    D_avg = (Do + Dr) / 2.0
    psi   = calcular_psi(delta_Ep, n)
    x_n   = calcular_eje_x_nicholson(nu, n, D_avg, T)

    ref_label = params["ref_grafico"]["etiqueta"]
    tabla = pd.DataFrame({
        "Scan rate (V/s)":                        nu,
        "sqrt(nu) ((V/s)^(1/2))":                datos["nu_sqrt"],
        f"E_pa (V vs. {ref_label})":              datos["Epa"],
        f"E_pc (V vs. {ref_label})":              datos["Epc"],
        "i_pa oxidacion (A)":                     datos["ipa"],
        "i_pc reduccion (A)":                     datos["ipc"],
        "i_pa / i_pc":                            np.where(
            np.abs(datos["ipc"]) > 1e-12,
            np.abs(datos["ipa"] / datos["ipc"]),
            np.nan,
        ),
        "dE_p (mV)":                              delta_Ep * 1000.0,
        "Psi adimensional (Nicholson)":           psi,
        "(pi*D*n*F/R*T*nu)^(-1/2) (s^1/2/cm^1/2)": x_n,
    })

    if fmt == "xlsx":
        try:
            import openpyxl
        except ImportError:
            raise ImportError(
                "openpyxl no está instalado. Instálelo con:\n"
                "    pip install openpyxl\n"
                "y vuelva a ejecutar el programa.")
        ruta = os.path.join(carpeta_out, "resultados_voltametria.xlsx")
        tabla.to_excel(ruta, index=False)
    else:
        ruta = os.path.join(carpeta_out, "resultados_voltametria.csv")
        tabla.to_csv(ruta, index=False, float_format="%.8e")
    print(f"  💾 Tabla de resultados guardada:\n     {ruta}")
    print()


def _guardar_cvs(
    registros: list,
    ciclo: int,
    referencia: str,
    carpeta_out: str,
    offset: float = 0.0,
    fmt: str = "xlsx",
) -> None:
    dfs = {}
    for reg in registros:
        df = reg["curvas"].get(ciclo)
        if df is None:
            continue
        nu_label = f"{reg['nu'] * 1000:.4g} mV/s"
        dfs[nu_label] = {
            f"Potencial (V vs. {referencia}) [{nu_label}]": df["Vf"].values + offset,
            f"Corriente (uA) [{nu_label}]":                 df["Im"].values * 1e6,
        }

    if not dfs:
        print("  ⚠️  No hay datos de CV para guardar.")
        return
    max_len = max(len(next(iter(d.values()))) for d in dfs.values())
    cols = {}
    for nu_label, d in dfs.items():
        for col_name, arr in d.items():
            padded = list(arr) + [float("nan")] * (max_len - len(arr))
            cols[col_name] = padded

    if fmt == "xlsx":
        try:
            import openpyxl  # noqa
        except ImportError:
            raise ImportError(
            "openpyxl no está instalado. Instálelo con:\n"
            "    pip install openpyxl\n"
            "y vuelva a ejecutar el programa.")
        ruta = os.path.join(carpeta_out, f"cvs_ciclo{ciclo}.xlsx")
        pd.DataFrame(cols).to_excel(ruta, index=False)
    else:
        ruta = os.path.join(carpeta_out, f"cvs_ciclo{ciclo}.csv")
        pd.DataFrame(cols).to_csv(ruta, index=False, float_format="%.8e")
    print(f"  💾 Datos de voltametrías por velocidad de barrido guardados:\n     {ruta}")
    print()


def graficar_delta_Ep(
    datos: dict,
    delta_Ep: np.ndarray,
    carpeta_out: str,
    motivo: str = "Randles",
) -> None:
    nu       = datos["nu"]
    dEp_mV   = delta_Ep * 1000.0

    fig, ax = plt.subplots(figsize=(12, 7))
    ax.semilogx(nu, dEp_mV, "s-", color="#1565C0", ms=7, lw=1.5,
                label=r"$\Delta E_p$")
    ax.set_xlabel(r"$\nu$ (V s$^{-1}$)", fontsize=11)
    ax.set_ylabel(r"$\Delta E_p$ (mV)", fontsize=11)
    ax.set_title(r"Separación de picos $\Delta E_p$ vs. $\nu$",
                 fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, which="both", ls="--", alpha=0.4)
    ruta_png = os.path.join(carpeta_out, "delta_Ep_vs_nu.png")
    fig.savefig(ruta_png, dpi=150, bbox_inches="tight")
    print("  📈 delta_Ep_vs_nu.png guardado.")
    msg_rs = (
        "Randles–Ševčík: utilice la región reversible (ΔEp ≈ constante y bajo).\n"
        "Cierre esta ventana y luego seleccione el rango de ajuste en la consola."
    )
    msg_ni = (
        "Nicholson: utilice la región cuasi-reversible (ΔEp creciente con ν).\n"
        "Cierre esta ventana y luego seleccione el rango de ajuste en la consola."
    )
    _instr = msg_rs if motivo == "Randles" else msg_ni
    _info_box(fig, _instr)
    fig.subplots_adjust(top=0.88, bottom=0.10, left=0.09, right=0.97)
    _maximizar_ventana(fig)
    plt.show(block=True)
    plt.close(fig)


def guardar_resultados(datos, delta_Ep, Do, Dr, k0, params, carpeta_out, fmt="xlsx"):
    _guardar_tabla(datos, delta_Ep, Do, Dr, k0, params, carpeta_out, fmt)


def guardar_cvs(registros, ciclo, referencia, carpeta_out, offset=0.0, fmt="xlsx"):
    _guardar_cvs(registros, ciclo, referencia, carpeta_out, offset, fmt)


def guardar_resumen_txt(params: dict, Do: float, Dr: float, k0: float,
                        carpeta_out: str) -> None:
    ruta = os.path.join(carpeta_out, "resumen_resultados.txt")
    ref_exp  = params["ref"]
    ref_graf = params["ref_grafico"]
    lineas = [
        "RESUMEN DE RESULTADOS — VOLTAMETRÍA CÍCLICA",
        "=" * 52,
        "",
        "Parámetros experimentales",
        f"  n  =  {params['n']}",
        f"  A  =  {params['A']:.3e} cm²",
        f"  C  =  {params['C']:.3e} mol/cm³",
        f"  T  =  {params['T']:.2f} K",
    ]
    if params["offset_V"] != 0.0:
        lineas += [
            "",
            "Electrodo de referencia (conversión de escala)",
            f"  {ref_exp['etiqueta']}  →  {ref_graf['etiqueta']}",
            f"  Offset  = {params['offset_V']:+.5f} V",
        ]
    lineas += [
        "",
        "Resultados",
        f"  D_O    =  {Do:.4e} cm²/s  (especie oxidada)",
        f"  D_R    =  {Dr:.4e} cm²/s  (especie reducida)",
        f"  D_prom =  {(Do + Dr) / 2:.4e} cm²/s",
        f"  k^0    =  {k0:.4e} cm/s",
        "",
        f"Archivos en: {carpeta_out}",
    ]
    with open(ruta, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lineas) + "\n")
    print(f"  💾 Resumen de texto guardado:\n     {ruta}")


def mostrar_resumen(params: dict, Do: float, Dr: float, k0: float) -> None:
    _sep("RESUMEN")
    print()
    print(f"  n  =  {params['n']}")
    print(f"  A  =  {_fmt_sci(params['A'])} cm²")
    print(f"  C  =  {_fmt_sci(params['C'])} mol/cm³")
    print(f"  T  =  {params['T']:.2f} K")
    print()
    ref_exp  = params["ref"]
    ref_graf = params["ref_grafico"]
    ref_label = ref_exp["etiqueta"]
    if params["offset_V"] != 0.0:
        ref_label = ref_graf["etiqueta"]
        print(f"  Electrodo de referencia (gráficos): {ref_graf['etiqueta']}")
        print(f"    E vs. SHE  = {ref_graf['E_vs_SHE']:+.5f} V")
        print(f"    Offset     = {params['offset_V']:+.5f} V")
    print(f"  Dₒ     =  {Do:.2e} cm²/s  (especie oxidada)")
    print(f"  Dᵣ     =  {Dr:.2e} cm²/s  (especie reducida)")
    print(f"  D_prom =  {(Do + Dr) / 2:.2e} cm²/s")
    print(f"  k⁰     =  {k0:.2e} cm/s")



def main():
    """Punto de entrada del programa. Ejecuta el pipeline completo:

    1.  Selección de archivos .DTA
    2.  Carpeta y formato de resultados
    3.  Parámetros experimentales (A, C, n, T, electrodo de referencia)
    4–5. Lectura de archivos y velocidades de barrido
    6.  Selección del ciclo a analizar
    8.  Gráficos de voltametría (individuales + combinado)
    9–10. Selección interactiva de baseline y corrección de corriente
    11. Análisis Randles–Ševčík → Dₒ, Dᵣ
    12. Separación de picos ΔEp + gráfico ΔEp vs ν
    13. Parámetro Ψ de Nicholson
    14. Cálculo de k⁰
    15. Guardado de resultados (tabla xlsx/csv, PNGs, resumen .txt)
    """
    W = 74
    top = "═" * W
    def _L(txt):
        pad = W - len(txt)
        return f"║{chr(32)*(pad//2)}{txt}{chr(32)*(pad - pad//2)}║"
    print()
    print(f"╔{top}╗")
    print(_L("ANÁLISIS DE VOLTAMETRÍA CÍCLICA"))
    print(_L("Randles–Ševčík  ·  Nicholson (+ Lavagnini)"))
    print(_L("Versión 0.95 (beta)  —  Python 3  (numpy · pandas · matplotlib · scipy)"))
    print(f"╠{top}╣")
    print(_L("Lic. Matías E. Regueiro Pschepiurca  (FCEyN - UBA)"))
    print(_L("en colaboración con Claude Sonnet 4.6  —  Marzo 2026"))
    print(f"╚{top}╝")

    carpeta_in, archivos = seleccionar_archivos()

    _pausa_y_limpiar()
    carpeta_out, fmt_salida = seleccionar_carpeta_resultados(carpeta_in)

    # Verificar openpyxl antes de comenzar el procesamiento.
    # Si no está instalado y se eligió xlsx, mejor fallar ahora que al guardar.
    if fmt_salida == "xlsx":
        try:
            import openpyxl  # noqa
        except ImportError:
            print()
            print("  ⚠️  openpyxl no está instalado y se eligió formato Excel.")
            print("     Instálelo con:  pip install openpyxl")
            print("     Luego vuelva a ejecutar el programa.")
            return

    _pausa_y_limpiar()
    params = solicitar_parametros()
    params["carpeta_out"] = carpeta_out
    offset     = params["offset_V"]
    referencia = params["referencia"]

    _pausa_y_limpiar()
    registros = leer_todos_los_archivos(archivos)

    ciclo = seleccionar_ciclo(registros)

    _pausa_y_limpiar()
    graficar_voltametrias(registros, ciclo, referencia, carpeta_out, offset, A=params["A"])

    _pausa_y_limpiar()
    datos = procesar_baselines(registros, ciclo, referencia, carpeta_out, offset)

    _pausa_y_limpiar()
    delta_Ep = calcular_separacion_picos(datos)

    _sep("12-B. ΔEp vs VELOCIDAD DE BARRIDO 📈")
    print()
    print("  Revise el gráfico para elegir el rango de ajuste en Randles–Ševčík.")
    print()
    graficar_delta_Ep(datos, delta_Ep, carpeta_out, motivo="Randles")

    _pausa_y_limpiar()
    Do, Dr = calcular_randles_sevcik(datos, params, carpeta_out)

    _sep("12-C. ΔEp vs VELOCIDAD DE BARRIDO (referencia para Nicholson) 📈")
    print()
    print("  Revise el gráfico para elegir el rango de ajuste en Nicholson.")
    print()
    graficar_delta_Ep(datos, delta_Ep, carpeta_out, motivo="Nicholson")

    _pausa_y_limpiar()
    k0 = calcular_k0(datos, delta_Ep, Do, Dr, params, carpeta_out)

    _pausa_y_limpiar()
    guardar_resultados(datos, delta_Ep, Do, Dr, k0, params, carpeta_out, fmt_salida)
    guardar_cvs(registros, ciclo, referencia, carpeta_out, offset, fmt_salida)
    guardar_resumen_txt(params, Do, Dr, k0, carpeta_out)
    mostrar_resumen(params, Do, Dr, k0)

    print()
    _sep()
    print("  ✅ Análisis finalizado correctamente.")
    _sep()
    print()
    print(f"  📁 Resultados guardados en:\n     {params.get('carpeta_out', '—')}")
    print()
    n_figs = len(plt.get_fignums())
    if n_figs > 0:
        input(f"  Presione ENTER para cerrar las {n_figs} ventana(s) de gráficos abiertas…")
    else:
        input("  Presione ENTER para finalizar…")
    plt.close("all")


if __name__ == "__main__":
    main()
