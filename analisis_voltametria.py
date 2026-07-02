"""
Cyclic Voltammetry Analyzer — Randles–Ševčík · Nicholson (+ Lavagnini)

Supports Gamry (.DTA) and Metrohm Autolab / NOVA (.txt / .csv) data files.
Bilingual user interface (Español / English), selected at startup.

Author: Lic. Matías E. Regueiro Pschepiurca (FCEyN - UBA)
in collaboration with Claude (Anthropic).
"""

import json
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
from scipy.signal import argrelextrema, find_peaks


# ══════════════════════════════════════════════════════════════════════════
# GLOBAL CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════

class _RepeatSelection(Exception):
    """Internal signal: the user asked to repeat the baseline selection.

    Used as a control signal between baseline_correction and process_baselines.
    Preferable to a magic string because it is explicit, typed and catchable
    with `except _RepeatSelection` without colliding with other RuntimeErrors.
    """


F = 96485.33212   # Faraday constant (C mol⁻¹), CODATA 2018
R = 8.314462618   # Universal gas constant (J mol⁻¹ K⁻¹), CODATA 2018

# Colors (Okabe–Ito colorblind-safe palette).
# Each branch uses a light/dark pair: light for the curve, dark for
# baseline lines, picked points and peak markers.
_COL_A      = "#D55E00"   # vermillion — anodic markers/baseline (forward)
_COL_C      = "#0072B2"   # blue       — cathodic markers/baseline (backward)
_COL_A_LINE = "#E69F00"   # orange     — anodic CV branch
_COL_C_LINE = "#56B4E9"   # sky blue   — cathodic CV branch

# Figure export settings. _SAVE_DPI = 300 matches the usual journal minimum;
# SAVE_SVG (asked in section 2) additionally writes a vector copy of every
# figure for publication-quality editing.
_SAVE_DPI = 300
SAVE_SVG  = False

# Peak detection parameters
_PEAK_START     = 0.10   # start of the search window (fraction of half-cycle)
_PEAK_END       = 0.80   # end of the search window
_PEAK_THRESHOLD = 0.50   # cathodic minimum must be ≥ 50 % of the absolute minimum

# Scientific quality thresholds (used only to warn the user, never to block).
_R2_MIN      = 0.98   # below this R² the Randles–Ševčík fit is flagged
_DODR_MAX    = 2.0    # |Dₒ/Dᵣ| above this is flagged before the Nicholson step
_IRREV_DEP_V = 0.212  # ΔEp above this (V) suggests a weakly reversible system

# Reference electrode table (key: name, label, E_vs_SHE_V, requires_pH)
REF_ELECTRODES = {
    "1":  ("SHE",               "SHE",                        0.000,    False),
    "2":  ("NHE",               "NHE",                        0.000,    False),
    "3":  ("RHE",               "RHE",                        None,     True ),
    "4":  ("SCE",               "SCE (sat.)",                 0.241,    False),
    "5":  ("CSE",               "Cu/CuSO₄",                  0.314,    False),
    "6":  ("Ag/AgCl (sat.)",    "Ag/AgCl (KCl sat.)",        0.197,    False),
    "7":  ("Ag/AgCl (3 M)",     "Ag/AgCl (3.0 M KCl)",       0.22249,  False),
    "8":  ("MSE (K₂SO₄ sat.)", "Hg/Hg₂SO₄ (K₂SO₄ sat.)",  0.640,    False),
    "9":  ("MSE (H₂SO₄)",      "Hg/Hg₂SO₄ (0.5 M H₂SO₄)", 0.680,    False),
    "10": ("other",             None,                          None,     False),
}


# ══════════════════════════════════════════════════════════════════════════
# INTERNATIONALIZATION (i18n)
# ══════════════════════════════════════════════════════════════════════════
# All user-facing strings live here as (Spanish, English) tuples.
# Use the helper  _t("key", **kwargs)  to retrieve them.

LANG = "es"   # set by select_language() at startup: "es" or "en"

MSG = {
    # ── Banner ────────────────────────────────────────────────────────────
    "banner_title":   ("ANÁLISIS DE VOLTAMETRÍA CÍCLICA",
                       "CYCLIC VOLTAMMETRY ANALYSIS"),
    "banner_methods": ("Randles–Ševčík  ·  Nicholson (+ Lavagnini)",
                       "Randles–Ševčík  ·  Nicholson (+ Lavagnini)"),
    "banner_version": ("Versión 1.4  —  Gamry · Autolab  —  Python 3",
                       "Version 1.4  —  Gamry · Autolab  —  Python 3"),
    "banner_author":  ("Lic. Matías E. Regueiro Pschepiurca  (FCEyN - UBA)",
                       "Lic. Matías E. Regueiro Pschepiurca  (FCEyN - UBA)"),
    "banner_collab":  ("en colaboración con Claude (Anthropic)",
                       "in collaboration with Claude (Anthropic)"),

    # ── Generic prompts / errors ──────────────────────────────────────────
    "err_invalid_option": ("  ⚠️  Opción inválida.", "  ⚠️  Invalid option."),
    "err_valid_number":   ("  ⚠️  Ingrese un número válido.",
                           "  ⚠️  Please enter a valid number."),
    "err_valid_int":      ("  ⚠️  Ingrese un número entero válido.",
                           "  ⚠️  Please enter a valid integer."),
    "err_gt":   ("  ⚠️  El valor debe ser mayor que {lim}.",
                 "  ⚠️  The value must be greater than {lim}."),
    "err_leq":  ("  ⚠️  El valor debe ser menor o igual a {lim}.",
                 "  ⚠️  The value must be less than or equal to {lim}."),
    "err_geq_int": ("  ⚠️  El valor debe ser mayor o igual a {lim}.",
                    "  ⚠️  The value must be greater than or equal to {lim}."),
    "err_leq_int": ("  ⚠️  El valor debe ser menor o igual a {lim}.",
                    "  ⚠️  The value must be less than or equal to {lim}."),
    "err_yn":   ("  ⚠️  Ingrese S para sí o N para no.",
                 "  ⚠️  Enter Y for yes or N for no."),
    "yn_brackets": ("  [S/N]: ", "  [Y/N]: "),
    "pause":    ("  Pulse ENTER para continuar…", "  Press ENTER to continue…"),
    "step_of":  ("Paso {n} de {total}", "Step {n} of {total}"),
    "warn_recap": ("  ⚠️  Advertencias registradas en esta etapa:",
                   "  ⚠️  Warnings recorded in this stage:"),
    "skipped_header": ("  ⚠️  Archivos omitidos durante el análisis:",
                       "  ⚠️  Files skipped during the analysis:"),
    "final_counts": ("  Archivos analizados: {ok}   ·   Archivos omitidos: {sk}",
                     "  Files analyzed: {ok}   ·   Files skipped: {sk}"),
    "skip_reason_nocycles": ("sin ciclos legibles", "no readable cycles"),
    "skip_reason_readerr":  ("error de lectura: {exc}", "read error: {exc}"),
    "skip_reason_nocycle_n": ("el ciclo {c} no está disponible",
                              "cycle {c} is not available"),
    "skip_reason_baseline": ("selección de línea de base omitida",
                             "baseline selection skipped"),
    "params_box_title": ("PARÁMETROS INGRESADOS", "PARAMETERS ENTERED"),
    "params_lbl_A":    ("Área WE",         "WE area"),
    "params_lbl_C":    ("Concentración",   "Concentration"),
    "params_lbl_n":    ("Electrones (n)",  "Electrons (n)"),
    "params_lbl_T":    ("Temperatura",     "Temperature"),
    "params_lbl_ref":  ("Referencia",      "Reference"),
    "params_lbl_conv": ("Conversión",      "Conversion"),

    # ── 0.2 Potentiostat selection ────────────────────────────────────────
    "sec_pstat":     ("0.2  POTENCIOSTATO 🔌", "0.2  POTENTIOSTAT 🔌"),
    "pstat_intro":   ("  Seleccione el potenciostato de origen de los datos:",
                      "  Select the potentiostat your data comes from:"),
    "pstat_opt1":    ("    1) Gamry    (archivos .DTA)",
                      "    1) Gamry    (.DTA files)"),
    "pstat_opt2":    ("    2) Autolab  (archivos .txt / .csv exportados desde NOVA)",
                      "    2) Autolab  (.txt / .csv files exported from NOVA)"),
    "pstat_prompt":  ("  Elija una opción [1 | 2]: ", "  Choose an option [1 | 2]: "),
    "pstat_ok":      ("  ✅ Potenciostato seleccionado: {name}",
                      "  ✅ Selected potentiostat: {name}"),

    # ── 1. File selection ─────────────────────────────────────────────────
    "sec_files":   ("1. SELECCIÓN DE ARCHIVOS 📂", "1. FILE SELECTION 📂"),
    "files_intro": ("  Coloque todos los archivos {ext} a analizar en una misma carpeta.\n"
                    "  Luego ingrese la ruta de esa carpeta a continuación.",
                    "  Place all the {ext} files to analyze in a single folder.\n"
                    "  Then enter the path to that folder below."),
    "files_path_prompt": ("  Ruta de la carpeta con archivos {ext}:\n  > ",
                          "  Path to the folder containing {ext} files:\n  > "),
    "err_path":      ("  ⚠️  Ruta no encontrada. Intente de nuevo.",
                      "  ⚠️  Path not found. Please try again."),
    "err_no_files":  ("  ⚠️  No se encontraron archivos {ext} en esa carpeta.",
                      "  ⚠️  No {ext} files were found in that folder."),
    "files_found":   ("\n  📂 {n} archivo(s) encontrado(s):",
                      "\n  📂 {n} file(s) found:"),

    # ── 2. Output folder & format ─────────────────────────────────────────
    "sec_outdir":     ("2. CARPETA DE RESULTADOS 💾", "2. RESULTS FOLDER 💾"),
    "outdir_default": ("  Los archivos procesados se guardarán por defecto en:\n  {path}",
                       "  Processed files will be saved by default to:\n  {path}"),
    "outdir_prompt":  ("  Si lo prefiere, ingrese una ruta personalizada,\n"
                       "  o bien pulse ENTER para usar la carpeta predeterminada:\n  > ",
                       "  If you prefer, enter a custom path,\n"
                       "  or press ENTER to use the default folder:\n  > "),
    "outdir_saved":   ("  💾 Los resultados y archivos procesados se guardarán en:\n     {path}",
                       "  💾 Results and processed files will be saved to:\n     {path}"),
    "fmt_title":  ("  Formato de los archivos de resultados:",
                   "  Output file format for the results:"),
    "fmt_opt1":   ("    1) Excel (.xlsx)  — recomendado",
                   "    1) Excel (.xlsx)  — recommended"),
    "fmt_opt2":   ("    2) CSV  (.csv)    — compatible con cualquier software",
                   "    2) CSV  (.csv)    — compatible with any software"),
    "fmt_choose": ("  Elija el formato [1 | 2]  (ENTER = 1): ",
                   "  Choose the format [1 | 2]  (ENTER = 1): "),
    "fmt_ok_xlsx": ("  ✅ Se guardarán archivos Excel (.xlsx)",
                    "  ✅ Excel files (.xlsx) will be saved"),
    "fmt_ok_csv":  ("  ✅ Se guardarán archivos CSV (.csv)",
                    "  ✅ CSV files (.csv) will be saved"),
    "default_outdir_name": ("resultados_voltametria", "cv_results"),

    # ── 3. Experimental parameters ────────────────────────────────────────
    "sec_params": ("3. PARÁMETROS EXPERIMENTALES ⚙️", "3. EXPERIMENTAL PARAMETERS ⚙️"),
    "sec_area":   ("3.1  Área del electrodo de trabajo (WE) ⚙️",
                   "3.1  Working electrode (WE) area ⚙️"),
    "area_opt1":  ("    1) Área del WE (en cm²)", "    1) WE area (in cm²)"),
    "area_opt2":  ("    2) Área del WE (en mm²)", "    2) WE area (in mm²)"),
    "area_opt3":  ("    3) Radio del WE",          "    3) WE radius"),
    "area_opt4":  ("    4) Diámetro del WE",       "    4) WE diameter"),
    "choose_1234": ("  Elija una opción [1 | 2 | 3 | 4]: ",
                    "  Choose an option [1 | 2 | 3 | 4]: "),
    "area_prompt_cm2": ("  Ingrese el área del electrodo de trabajo (WE) en cm²: ",
                        "  Enter the working electrode (WE) area in cm²: "),
    "area_prompt_mm2": ("  Ingrese el área del electrodo de trabajo (WE) en mm²: ",
                        "  Enter the working electrode (WE) area in mm²: "),
    "area_result": ("  → El área del electrodo de trabajo (WE) es: {a_fmt} cm²",
                    "  → The working electrode (WE) area is: {a_fmt} cm²"),
    "dim_units_title": ("  Unidades del {dim} del electrodo de trabajo (WE):",
                        "  Units of the WE {dim}:"),
    "radius_word":   ("radio",    "radius"),
    "diameter_word": ("diámetro", "diameter"),
    "unit_mm":  ("    1) mm", "    1) mm"),
    "unit_cm":  ("    2) cm", "    2) cm"),
    "choose_unit_12": ("  Elija una unidad [1 | 2]: ", "  Choose a unit [1 | 2]: "),
    "diam_hint": ("  💡 Diámetros estándar comunes: 1.0 mm, 1.6 mm, 3.0 mm, 10.0 mm",
                  "  💡 Common standard diameters: 1.0 mm, 1.6 mm, 3.0 mm, 10.0 mm"),
    "dim_prompt": ("  Ingrese el {dim} del electrodo de trabajo (WE) en {unit}: ",
                   "  Enter the WE {dim} in {unit}: "),

    "sec_conc":  ("3.2  Concentración de la especie redox ⚙️",
                  "3.2  Redox species concentration ⚙️"),
    "conc_units_title": ("  Unidades para la concentración de la especie redox:",
                         "  Units for the redox species concentration:"),
    "conc_prompt": ("  Concentración de la especie redox en {u}: ",
                    "  Redox species concentration in {u}: "),
    "conc_result": ("  → Concentración: {c_fmt} mol/cm³",
                    "  → Concentration: {c_fmt} mol/cm³"),

    "sec_n":   ("3.3  Número de electrones ⚙️", "3.3  Number of electrons ⚙️"),
    "n_prompt": ("  Número de electrones transferidos (n): ",
                 "  Number of electrons transferred (n): "),

    "sec_T": ("3.4  Temperatura ⚙️", "3.4  Temperature ⚙️"),
    "T_units_title": ("  Unidades de la temperatura (T):",
                      "  Temperature (T) units:"),
    "T_opt1": ("    1) Kelvin  (K)",      "    1) Kelvin  (K)"),
    "T_opt2": ("    2) Celsius (°C)",     "    2) Celsius (°C)"),
    "T_opt3": ("    3) Fahrenheit (°F)",  "    3) Fahrenheit (°F)"),
    "choose_unit_123": ("  Elija una unidad [1 | 2 | 3]: ",
                        "  Choose a unit [1 | 2 | 3]: "),
    "T_prompt_K": ("  Ingrese la temperatura en Kelvin (K): ",
                   "  Enter the temperature in Kelvin (K): "),
    "T_prompt_C": ("  Ingrese la temperatura en Celsius (°C): ",
                   "  Enter the temperature in Celsius (°C): "),
    "T_prompt_F": ("  Ingrese la temperatura en Fahrenheit (°F): ",
                   "  Enter the temperature in Fahrenheit (°F): "),
    "T_conv": ("  → {orig} corresponden a {tk:.2f} K",
               "  → {orig} corresponds to {tk:.2f} K"),

    "sec_ref": ("3.5  Electrodo de referencia (RE) ⚙️",
                "3.5  Reference electrode (RE) ⚙️"),
    "ref_select_title": ("  Seleccione el electrodo de referencia (RE) utilizado:",
                         "  Select the reference electrode (RE) used:"),
    "ref_default_note": ("  Si pulsa ENTER sin seleccionar, se usará Ag/AgCl (3.0 M KCl) por defecto.",
                         "  If you press ENTER without selecting, Ag/AgCl (3.0 M KCl) will be used by default."),
    "ref_option_prompt": ("  Opción [1–10 o ENTER]: ", "  Option [1–10 or ENTER]: "),
    "err_ref_option": ("  ⚠️  Opción inválida (1–10).", "  ⚠️  Invalid option (1–10)."),
    "ref_ph_prompt":  ("  pH de la solución [0–14]: ", "  Solution pH [0–14]: "),
    "ref_rhe_result": ("  → E(RHE) = {e:.5f} V vs. SHE", "  → E(RHE) = {e:.5f} V vs. SHE"),
    "ref_other_name": ("  Nombre del electrodo: ", "  Electrode name: "),
    "ref_other_pot":  ("  Potencial vs. SHE (V): ", "  Potential vs. SHE (V): "),
    "ref_selected":   ("  ✅ Seleccionado: {lab}  (E = {e:+.5f} V vs. SHE)",
                       "  ✅ Selected: {lab}  (E = {e:+.5f} V vs. SHE)"),
    "ref_row6":  ("Ag/AgCl (KCl saturado)",  "Ag/AgCl (saturated KCl)"),
    "ref_row8":  ("Hg/Hg₂SO₄ (K₂SO₄ saturado, MSE)", "Hg/Hg₂SO₄ (saturated K₂SO₄, MSE)"),
    "ref_row10": ("Otro (ingresar manualmente)", "Other (enter manually)"),

    "sec_conv": ("3.6  Conversión de escala de potencial (opcional) ⚙️",
                 "3.6  Potential scale conversion (optional) ⚙️"),
    "params_confirm_q": ("  ¿Confirmar estos parámetros?", "  Confirm these parameters?"),
    "params_edit_title": ("  ¿Qué parámetro desea corregir?",
                          "  Which parameter do you want to correct?"),
    "params_edit_opts": ("    1) Área del WE\n"
                         "    2) Concentración\n"
                         "    3) Número de electrones (n)\n"
                         "    4) Temperatura\n"
                         "    5) Electrodo de referencia y conversión",
                         "    1) WE area\n"
                         "    2) Concentration\n"
                         "    3) Number of electrons (n)\n"
                         "    4) Temperature\n"
                         "    5) Reference electrode and conversion"),
    "choose_12345": ("  Elija una opción [1 | 2 | 3 | 4 | 5]: ",
                     "  Choose an option [1 | 2 | 3 | 4 | 5]: "),
    "params_T_rhe_note": ("  ℹ️  La temperatura cambió y la referencia es RHE — vuelva a\n"
                          "     seleccionarla (opción 5) para recalcular su potencial con la nueva T.",
                          "  ℹ️  The temperature changed and the reference is RHE — re-select\n"
                          "     it (option 5) so its potential is recomputed with the new T."),
    "conv_exp": ("  Electrodo experimental: {lab}", "  Experimental electrode: {lab}"),
    "conv_question": ("  ¿Desea convertir los potenciales a otro electrodo de referencia\n"
                      "  para los gráficos y la tabla de resultados?",
                      "  Do you want to convert the potentials to another reference electrode\n"
                      "  for the plots and the results table?"),
    "conv_dest_title": ("  Seleccione el electrodo de DESTINO:",
                        "  Select the TARGET electrode:"),
    "conv_active": ("  ✅ Conversión activa:\n     {a}  →  {b}\n     Offset: {off:+.5f} V",
                    "  ✅ Conversion enabled:\n     {a}  →  {b}\n     Offset: {off:+.5f} V"),
    # ── 4. Reading files ──────────────────────────────────────────────────
    "sec_read":  ("4. LECTURA DE ARCHIVOS ({pstat}) 📄",
                  "4. READING FILES ({pstat}) 📄"),
    "read_col_file":   ("Archivo", "File"),
    "read_col_cycles": ("Ciclos",  "Cycles"),
    "read_no_cycles":  ("  ⚠️  {name}: sin ciclos. Omitiendo.",
                        "  ⚠️  {name}: no cycles found. Skipping."),
    "read_cycles_suffix": ("ciclo(s)", "cycle(s)"),
    "read_none_err": ("No se pudo leer ningún archivo de datos.",
                      "No data file could be read."),
    "scanrate_missing": ("SCANRATE no encontrado en '{name}'.",
                         "SCANRATE not found in '{name}'."),
    "autolab_cols_err": ("No se reconocieron las columnas de potencial/corriente del archivo Autolab.\n"
                         "     Se esperan encabezados como 'WE(1).Potential (V)' o 'Potential applied (V)',\n"
                         "     y 'WE(1).Current (A)'. Exporte los datos desde NOVA con esas columnas.",
                         "Could not recognize the potential/current columns of the Autolab file.\n"
                         "     Expected headers such as 'WE(1).Potential (V)' or 'Potential applied (V)',\n"
                         "     and 'WE(1).Current (A)'. Export the data from NOVA with those columns."),
    "autolab_nu_note": ("  ℹ️  Los archivos Autolab no incluyen la velocidad de barrido como metadato.\n"
                        "     El programa la estima a partir de dE/dt y le pedirá confirmarla.",
                        "  ℹ️  Autolab files do not include the scan rate as metadata.\n"
                        "     The program estimates it from dE/dt and will ask you to confirm it."),
    "autolab_nu_prompt": ("     ν estimada = {nu} mV/s  →  ENTER para aceptar, o ingrese el valor correcto (mV/s): ",
                          "     Estimated ν = {nu} mV/s  →  ENTER to accept, or type the correct value (mV/s): "),
    "autolab_nu_manual": ("     No se pudo estimar ν. Ingrese la velocidad de barrido (mV/s): ",
                          "     ν could not be estimated. Enter the scan rate (mV/s): "),

    # ── 5. Cycle selection ────────────────────────────────────────────────
    "sec_cycle": ("5. SELECCIÓN DEL CICLO", "5. CYCLE SELECTION"),
    "cycles_avail": ("  Ciclos disponibles en todos los archivos: 1 – {m}",
                     "  Cycles available in all files: 1 – {m}"),
    "cycle_prompt": ("  ¿Qué ciclo analizar? [1–{m}]: ",
                     "  Which cycle do you want to analyze? [1–{m}]: "),
    "cycle_auto": ("  ✅ Todos los archivos tienen un único ciclo — se analizará el ciclo 1.",
                   "  ✅ All files contain a single cycle — cycle 1 will be analyzed."),

    # ── 6. CV plots ───────────────────────────────────────────────────────
    "sec_plots": ("6. GRÁFICOS DE VOLTAMETRÍA 📈", "6. VOLTAMMETRY PLOTS 📈"),
    "plot_mode_title": ("  Modo de corriente para los gráficos:",
                        "  Current mode for the plots:"),
    "plot_mode1": ("    1) Corriente absoluta  (µA)", "    1) Absolute current  (µA)"),
    "plot_mode2": ("    2) Densidad de corriente  (µA/cm²)", "    2) Current density  (µA/cm²)"),
    "plot_mode3": ("    3) Ambos  (genera dos conjuntos de archivos)",
                   "    3) Both  (generates two sets of files)"),
    "choose_123": ("  Elija el modo [1 | 2 | 3]  (ENTER = 1): ",
                   "  Choose the mode [1 | 2 | 3]  (ENTER = 1): "),
    "no_area_warn": ("  ⚠️  No se dispone del área — se usará corriente absoluta.",
                     "  ⚠️  Area not available — absolute current will be used."),
    "label_abs":  ("corriente absoluta (µA)",       "absolute current (µA)"),
    "label_dens": ("densidad de corriente (µA/cm²)", "current density (µA/cm²)"),
    "saving_individual": ("  6.1  CVs individuales ({lab}) → guardando…",
                          "  6.1  Individual CVs ({lab}) → saving…"),
    "saved_n_cvs": ("  ✅ {n} CV(s) guardado(s).", "  ✅ {n} CV(s) saved."),
    "combined_opening": ("  6.2  CV combinado ({lab}) → se abrirá en pantalla…",
                         "  6.2  Combined CV ({lab}) → opening on screen…"),
    "xlabel_potential": ("Potencial (V vs. {ref})", "Potential (V vs. {ref})"),
    "cv_title": ("{name}  —  ν = {nu} mV/s,  ciclo {c}",
                 "{name}  —  ν = {nu} mV/s,  cycle {c}"),
    "combined_title": ("Voltametrías cíclicas combinadas — ciclo {c}",
                       "Combined cyclic voltammograms — cycle {c}"),
    "combined_saved": ("  📈 {fname} guardado.", "  📈 {fname} saved."),
    "combined_review": ("  → Revise el gráfico y cierre la ventana para continuar.",
                        "  → Review the plot and close the window to continue."),
    "combined_infobox": ("Voltametrías cíclicas combinadas.\nRevise las curvas y cierre esta ventana para continuar.",
                         "Combined cyclic voltammograms.\nReview the curves and close this window to continue."),

    # ── 7. Baseline selection ─────────────────────────────────────────────
    "sec_baseline": ("7. SELECCIÓN DE LÍNEA DE BASE Y CORRECCIÓN DE CORRIENTE 📍",
                     "7. BASELINE SELECTION AND CURRENT CORRECTION 📍"),
    "baseline_intro": ("  Para cada CV: seleccione 4 puntos sobre la curva y presione ✔ Finalizar.",
                       "  For each CV: select 4 points on the curve and press ✔ Finish."),
    "baseline_ascii": ("\n"
        "     Guía:   rama ANÓDICA  (naranja):   P1 ●────● P2   ······   ▲ pico\n"
        "             rama CATÓDICA (azul):      P3 ●────● P4   ······   ▼ pico\n"
        "     Cada par de puntos se ubica FUERA del pico, sobre la corriente de base.",
        "\n"
        "     Guide:  ANODIC branch  (orange):   P1 ●────● P2   ······   ▲ peak\n"
        "             CATHODIC branch (blue):    P3 ●────● P4   ······   ▼ peak\n"
        "     Each pair of points is placed AWAY from the peak, on the background current."),
    "cycle_missing": ("  ⚠️  Ciclo {c} no disponible en '{name}'.",
                      "  ⚠️  Cycle {c} not available in '{name}'."),
    "selecting": ("  Seleccionando línea de base: {name}",
                  "  Selecting baseline: {name}"),
    "sel_done":  ("  ✔  Línea de base completada: {name}",
                  "  ✔  Baseline completed: {name}"),
    "sel_incomplete": ("Selección incompleta en '{name}' ({n}/4 puntos).",
                       "Incomplete selection in '{name}' ({n}/4 points)."),
    "repeat_q":  ("  ¿Repetir selección? [s/n]: ", "  Repeat selection? [y/n]: "),
    "skipping":  ("  Omitiendo '{name}'.", "  Skipping '{name}'."),
    "repeating": ("  🔄  Repitiendo selección para '{name}'…",
                  "  🔄  Repeating selection for '{name}'…"),
    "need2_err": ("Se necesitan al menos 2 archivos procesados.",
                  "At least 2 processed files are required."),
    "branch_anodic":   ("Rama anódica (forward) — P1, P2",
                        "Anodic branch (forward) — P1, P2"),
    "branch_cathodic": ("Rama catódica (backward) — P3, P4",
                        "Cathodic branch (backward) — P3, P4"),
    "branch_anodic_s":   ("Rama anódica (forward)",   "Anodic branch (forward)"),
    "branch_cathodic_s": ("Rama catódica (backward)", "Cathodic branch (backward)"),
    "btn_undo":   ("↩  Deshacer",  "↩  Undo"),
    "btn_finish": ("✔  Finalizar", "✔  Finish"),
    "picker_missing": ("⚠  Faltan {k} punto(s).  Continúe seleccionando y presione ✔ Finalizar.",
                       "⚠  {k} point(s) missing.  Keep selecting and press ✔ Finish."),
    "ano_abbrev": ("ano.", "ano."),
    "cat_abbrev": ("cat.", "cat."),
    "picker_instr0": ("Seleccione 4 puntos de línea de base, FUERA de los picos ▲▼\n"
                      "P1–P2: rama ANÓDICA (naranja)   ·   P3–P4: rama CATÓDICA (azul)",
                      "Select 4 baseline points, AWAY from the ▲▼ peaks\n"
                      "P1–P2: ANODIC branch (orange)   ·   P3–P4: CATHODIC branch (blue)"),
    "picker_instr1": ("Punto {n} de 4  —  Clic en la rama ANÓDICA (naranja)\n"
                      "↩ Deshacer si se equivoca",
                      "Point {n} of 4  —  Click on the ANODIC branch (orange)\n"
                      "↩ Undo if you make a mistake"),
    "picker_instr2": ("P1, P2 anódico  ✔\nAhora P3 en la rama CATÓDICA (azul), fuera del pico",
                      "P1, P2 anodic  ✔\nNow P3 on the CATHODIC branch (blue), away from the peak"),
    "picker_instr3": ("P1, P2 anódico  ✔     P3 catódico  ✔\n"
                      "Falta P4  →  clic en la rama CATÓDICA (azul), fuera del pico",
                      "P1, P2 anodic  ✔     P3 cathodic  ✔\n"
                      "P4 missing  →  click on the CATHODIC branch (blue), away from the peak"),
    "picker_instr4": ("✔  4/4 puntos seleccionados\nRevise las marcas y presione  ✔ Finalizar  para confirmar",
                      "✔  4/4 points selected\nReview the markers and press  ✔ Finish  to confirm"),
    "peak_hint_lbl": ("▲▼ pico detectado (guía)", "▲▼ detected peak (guide)"),
    "baseline_anodic_lbl":   ("Línea de base anódica",  "Anodic baseline"),
    "baseline_cathodic_lbl": ("Línea de base catódica", "Cathodic baseline"),
    "baseline_fig_title": ("Corrección de línea de base — {name}",
                           "Baseline correction — {name}"),
    "btn_redo_baseline": ("↩  Volver a seleccionar la línea de base",
                          "↩  Re-select the baseline"),
    "btn_fix_peaks": ("✎  Corregir máximo y/o mínimo", "✎  Adjust maximum and/or minimum"),
    "btn_continue":  ("✔  Continuar  ▶", "✔  Continue  ▶"),
    "review_infobox": ("Corrección de línea de base aplicada.\n"
                       "Verifique que ▲ (máximo anódico) y ▼ (mínimo catódico) estén bien posicionados.\n"
                       "  ✎ Corregir máximo y/o mínimo  →  para ajustar los picos manualmente\n"
                       "  ↩ Volver a seleccionar la línea de base  →  para repetir la selección de P1–P4",
                       "Baseline correction applied.\n"
                       "Check that ▲ (anodic maximum) and ▼ (cathodic minimum) are properly placed.\n"
                       "  ✎ Adjust maximum and/or minimum  →  to fix the peaks manually\n"
                       "  ↩ Re-select the baseline  →  to repeat the P1–P4 selection"),
    "peak_fig_title": ("Corrección de picos  —  clic en la rama naranja para mover ▲, en la azul para mover ▼",
                       "Peak adjustment  —  click on the orange branch to move ▲, on the blue one to move ▼"),
    "peak_infobox": ("Los marcadores ▲ y ▼ muestran la posición actual de los picos.\n"
                     "Clic en la rama NARANJA  →  mueve el máximo anódico (▲)\n"
                     "Clic en la rama AZUL  →  mueve el mínimo catódico (▼)  ·  ✔ Confirmar para aceptar",
                     "Markers ▲ and ▼ show the current peak positions.\n"
                     "Click on the ORANGE branch  →  moves the anodic maximum (▲)\n"
                     "Click on the BLUE branch  →  moves the cathodic minimum (▼)  ·  ✔ Confirm to accept"),
    "btn_confirm": ("✔  Confirmar", "✔  Confirm"),

    # ── 9. Randles–Ševčík ────────────────────────────────────────────────
    "sec_randles": ("9.2  ANÁLISIS RANDLES–ŠEVČÍK 📈", "9.2  RANDLES–ŠEVČÍK ANALYSIS 📈"),
    "speeds_avail": ("\n  Velocidades disponibles ({desc}):",
                     "\n  Available scan rates ({desc}):"),
    "formats_hint": ("  Formatos: ENTER = todos  ·  '0-4' = rango  ·  '0-3,5-7' = rangos  ·  '0,2,4' = sueltos",
                     "  Formats: ENTER = all  ·  '0-4' = range  ·  '0-3,5-7' = ranges  ·  '0,2,4' = individual"),
    "auto_hint_le": ("            'auto X' = seleccionar automáticamente los puntos con ΔEp ≤ X mV (ej.: 'auto 80')",
                     "            'auto X' = automatically select the points with ΔEp ≤ X mV (e.g., 'auto 80')"),
    "auto_hint_ge": ("            'auto X' = seleccionar automáticamente los puntos con ΔEp ≥ X mV (ej.: 'auto 80')",
                     "            'auto X' = automatically select the points with ΔEp ≥ X mV (e.g., 'auto 80')"),
    "using_n": ("  ✅ Usando {n} velocidad(es): índices {lst}",
                "  ✅ Using {n} scan rate(s): indices {lst}"),
    "err_idx_format": ("  ⚠️  Formato inválido. Ejemplos: '0-4'  ·  '0-3,5-7'  ·  '0,2,5'  ·  'auto 80'",
                       "  ⚠️  Invalid format. Examples: '0-4'  ·  '0-3,5-7'  ·  '0,2,5'  ·  'auto 80'"),
    "err_auto_none": ("  ⚠️  Ningún punto cumple ΔEp {cmp} {thr:.0f} mV.",
                      "  ⚠️  No point satisfies ΔEp {cmp} {thr:.0f} mV."),
    "neg_slope_a": ("  ⚠️  Pendiente anódica negativa — se usó el valor absoluto para Dₒ.\n"
                    "     Posibles causas:\n"
                    "       • línea de base anódica mal ubicada\n"
                    "       • pico anódico mal seleccionado\n"
                    "       • convención de signo de la corriente invertida en los datos",
                    "  ⚠️  Negative anodic slope — absolute value used for Dₒ.\n"
                    "     Possible causes:\n"
                    "       • misplaced anodic baseline\n"
                    "       • wrongly selected anodic peak\n"
                    "       • inverted current-sign convention in the data"),
    "neg_slope_c": ("  ⚠️  Pendiente catódica negativa — se usó el valor absoluto para Dᵣ.\n"
                    "     Posibles causas:\n"
                    "       • línea de base catódica mal ubicada\n"
                    "       • pico catódico mal seleccionado\n"
                    "       • convención de signo de la corriente invertida en los datos",
                    "  ⚠️  Negative cathodic slope — absolute value used for Dᵣ.\n"
                    "     Possible causes:\n"
                    "       • misplaced cathodic baseline\n"
                    "       • wrongly selected cathodic peak\n"
                    "       • inverted current-sign convention in the data"),
    "do_fail": ("No se pudo calcular Dₒ. Verifique la línea de base.",
                "Dₒ could not be calculated. Check the baseline data."),
    "dr_fail": ("No se pudo calcular Dᵣ. Verifique la línea de base.",
                "Dᵣ could not be calculated. Check the baseline data."),
    "d_out_of_range": ("  ⚠️  {lbl} fuera del rango típico (10⁻⁸–10⁻⁴ cm²/s).\n"
                       "     Posibles causas:\n"
                       "       • línea de base o picos mal seleccionados\n"
                       "       • área o concentración mal ingresadas (revise las unidades)\n"
                       "       • rango de velocidades de barrido inadecuado",
                       "  ⚠️  {lbl} outside the typical range (10⁻⁸–10⁻⁴ cm²/s).\n"
                       "     Possible causes:\n"
                       "       • misplaced baseline or peaks\n"
                       "       • wrong area or concentration input (check the units)\n"
                       "       • inadequate scan-rate range"),
    "rs_suptitle": ("Análisis Randles–Ševčík", "Randles–Ševčík analysis"),
    "used_lbl":   ("Puntos utilizados en el ajuste", "Points used in the fit"),
    "unused_lbl": ("Puntos excluidos del ajuste",    "Points excluded from the fit"),
    "used_fit_lbl": ("Puntos utilizados en el ajuste", "Points used in the fit"),
    "rs_infobox": ("Revise la linealidad. Use ↩ Repetir selección para cambiar el rango de ajuste.",
                   "Check the linearity. Use ↩ Repeat selection to change the fitting range."),
    "btn_repeat_sel": ("↩  Repetir selección", "↩  Repeat selection"),
    "png_saved": ("  📈 {fname} guardado.", "  📈 {fname} saved."),
    "desc_randles":   ("Randles–Ševčík", "Randles–Ševčík"),
    "desc_nicholson": ("Nicholson (k⁰)", "Nicholson (k⁰)"),

    # ── Scientific quality warnings ───────────────────────────────────────
    "warn_lowR2": ("  ⚠️  R² bajo en el ajuste {branch} (R² = {r2:.4f} < {thr:.2f}).\n"
                   "     El coeficiente de difusión puede no ser fiable. Posibles causas:\n"
                   "       • un punto atípico dentro del rango elegido\n"
                   "       • línea de base inconsistente entre archivos\n"
                   "       • rango con ΔEp muy variable (mezcla de regímenes)\n"
                   "     Pruebe ↩ Repetir selección acotando el rango de velocidades.",
                   "  ⚠️  Low R² in the {branch} fit (R² = {r2:.4f} < {thr:.2f}).\n"
                   "     The diffusion coefficient may be unreliable. Possible causes:\n"
                   "       • an outlier inside the chosen range\n"
                   "       • inconsistent baseline between files\n"
                   "       • a range with highly variable ΔEp (mixed regimes)\n"
                   "     Try ↩ Repeat selection narrowing the scan-rate range."),
    "warn_branch_a": ("anódico", "anodic"),
    "warn_branch_c": ("catódico", "cathodic"),
    "warn_do_dr": ("  ⚠️  Dₒ y Dᵣ difieren en un factor de {ratio:.1f} (Dₒ/Dᵣ).\n"
                   "     El método de Nicholson supone Dₒ ≈ Dᵣ; con esta diferencia\n"
                   "     k⁰ tiene mayor incertidumbre (Nicholson, 1965).",
                   "  ⚠️  Dₒ and Dᵣ differ by a factor of {ratio:.1f} (Dₒ/Dᵣ).\n"
                   "     The Nicholson method assumes Dₒ ≈ Dᵣ; with this difference\n"
                   "     k⁰ carries higher uncertainty (Nicholson, 1965)."),
    "warn_irrev": ("  ⚠️  El rango elegido incluye ΔEp > {lim:.0f} mV (sistema poco reversible).\n"
                   "     Randles–Ševčík supone reversibilidad; D podría no ser válido.",
                   "  ⚠️  The chosen range includes ΔEp > {lim:.0f} mV (weakly reversible).\n"
                   "     Randles–Ševčík assumes reversibility; D may not be valid."),

    # ── 8. Peak separation ────────────────────────────────────────────────
    "sec_dEp": ("8. SEPARACIÓN DE PICOS (ΔEp)", "8. PEAK SEPARATION (ΔEp)"),
    "sec_dEp_B": ("9.1  ΔEp vs VELOCIDAD DE BARRIDO — elección del rango 📈",
                  "9.1  ΔEp vs SCAN RATE — range selection 📈"),
    "dEp_review_rs": ("  Revise el gráfico para elegir el rango de ajuste en Randles–Ševčík.",
                      "  Review the plot to choose the fitting range for Randles–Ševčík."),
    "sec_dEp_C": ("10.1  ΔEp vs VELOCIDAD DE BARRIDO — referencia para Nicholson 📈",
                  "10.1  ΔEp vs SCAN RATE — reference for Nicholson 📈"),
    "dEp_review_ni": ("  Revise el gráfico para elegir el rango de ajuste en Nicholson.",
                      "  Review the plot to choose the fitting range for Nicholson."),
    "dEp_title": ("Separación de picos $\\Delta E_p$ vs. $\\nu$",
                  "Peak separation $\\Delta E_p$ vs. $\\nu$"),
    "dEp_infobox_rs": ("Randles–Ševčík: utilice la región reversible (ΔEp ≈ constante y bajo).\n"
                       "Cierre esta ventana y luego seleccione el rango de ajuste en la consola.",
                       "Randles–Ševčík: use the reversible region (ΔEp ≈ constant and low).\n"
                       "Close this window and then select the fitting range in the console."),
    "dEp_infobox_ni": ("Nicholson: utilice la región cuasi-reversible (ΔEp creciente con ν).\n"
                       "Cierre esta ventana y luego seleccione el rango de ajuste en la consola.",
                       "Nicholson: use the quasi-reversible region (ΔEp increasing with ν).\n"
                       "Close this window and then select the fitting range in the console."),

    # ── 10. Nicholson / k⁰ ────────────────────────────────────────────────
    "sec_k0": ("10.2  CÁLCULO DE k⁰", "10.2  CALCULATION OF k⁰"),
    "ni_flag_note": ("     ⚠  ΔEp fuera del dominio clásico de Nicholson (60–212 mV):\n"
                     "        entre 212 y 299 mV se aplica la extensión de Lavagnini (menor exactitud);\n"
                     "        fuera de 60–299 mV, Ψ no está definido y el punto se excluirá del ajuste.",
                     "     ⚠  ΔEp outside the classical Nicholson domain (60–212 mV):\n"
                     "        between 212 and 299 mV the Lavagnini extension is applied (lower accuracy);\n"
                     "        outside 60–299 mV, Ψ is not defined and the point will be dropped from the fit."),
    "ni_dropped": ("  ⚠️  {n} punto(s) seleccionados con Ψ no definido — excluidos del ajuste:",
                   "  ⚠️  {n} selected point(s) with undefined Ψ — dropped from the fit:"),
    "ni_need2": ("  ⚠️  Se necesitan al menos 2 puntos con Ψ definido para realizar el ajuste.",
                 "  ⚠️  At least 2 points with defined Ψ are needed for the fit."),
    "ni_ylabel": ("$\\Psi$ — Parámetro adimensional de Nicholson",
                  "$\\Psi$ — Nicholson dimensionless parameter"),
    "ni_title": ("Método de Nicholson — k⁰", "Nicholson method — k⁰"),
    "ni_fit_lbl": ("Ψ = {p}·x + {b}\nR² = {r2:.6f}\nk⁰ = pendiente = {k0} cm/s",
                   "Ψ = {p}·x + {b}\nR² = {r2:.6f}\nk⁰ = slope = {k0} cm/s"),
    "ni_infobox": ("Revise la linealidad. Use ↩ Repetir selección para cambiar el rango de ajuste.",
                   "Check the linearity. Use ↩ Repeat selection to change the fitting range."),

    # ── 11. Results / saving ──────────────────────────────────────────────
    "sec_results": ("11. RESULTADOS FINALES 💾", "11. FINAL RESULTS 💾"),
    "openpyxl_warn": ("  ⚠️  openpyxl no está instalado y se eligió formato Excel.\n"
                      "     Instálelo con:  pip install openpyxl\n"
                      "     Luego vuelva a ejecutar el programa.",
                      "  ⚠️  openpyxl is not installed and the Excel format was chosen.\n"
                      "     Install it with:  pip install openpyxl\n"
                      "     Then run the program again."),
    "openpyxl_err": ("openpyxl no está instalado. Instálelo con:\n    pip install openpyxl\ny vuelva a ejecutar el programa.",
                     "openpyxl is not installed. Install it with:\n    pip install openpyxl\nand run the program again."),
    "table_saved": ("  💾 Tabla de resultados guardada:\n     {path}",
                    "  💾 Results table saved:\n     {path}"),
    "cvs_saved": ("  💾 Datos de voltametrías por velocidad de barrido guardados:\n     {path}",
                  "  💾 Voltammetry data per scan rate saved:\n     {path}"),
    "no_cv_data": ("  ⚠️  No hay datos de CV para guardar.",
                   "  ⚠️  No CV data to save."),
    "summary_saved": ("  💾 Resumen de texto guardado:\n     {path}",
                      "  💾 Text summary saved:\n     {path}"),
    "col_scanrate": ("Scan rate (V/s)", "Scan rate (V/s)"),
    "col_ipa": ("i_pa oxidacion (A)", "i_pa oxidation (A)"),
    "col_ipc": ("i_pc reduccion (A)", "i_pc reduction (A)"),
    "col_pot": ("Potencial (V vs. {ref}) [{nu}]", "Potential (V vs. {ref}) [{nu}]"),
    "col_cur": ("Corriente (µA) [{nu}]",          "Current (µA) [{nu}]"),
    "summary_header": ("RESUMEN DE RESULTADOS — VOLTAMETRÍA CÍCLICA",
                       "RESULTS SUMMARY — CYCLIC VOLTAMMETRY"),
    "summary_params": ("Parámetros experimentales", "Experimental parameters"),
    "summary_refconv": ("Electrodo de referencia (conversión de escala)",
                        "Reference electrode (scale conversion)"),
    "summary_results": ("Resultados", "Results"),
    "summary_do": ("  D_O    =  {v} ± {dv} cm²/s  (especie oxidada)",
                   "  D_O    =  {v} ± {dv} cm²/s  (oxidized species)"),
    "summary_dr": ("  D_R    =  {v} ± {dv} cm²/s  (especie reducida)",
                   "  D_R    =  {v} ± {dv} cm²/s  (reduced species)"),
    "summary_davg": ("  D_prom =  {v} ± {dv} cm²/s",
                     "  D_avg  =  {v} ± {dv} cm²/s"),
    "summary_files": ("Archivos en: {path}", "Files in: {path}"),
    "sec_summary": ("RESUMEN", "SUMMARY"),
    "console_refplots": ("  Electrodo de referencia (gráficos): {lab}",
                         "  Reference electrode (plots): {lab}"),
    "console_do": ("  Dₒ     =  {v} ± {dv} cm²/s  (especie oxidada)",
                   "  Dₒ     =  {v} ± {dv} cm²/s  (oxidized species)"),
    "console_dr": ("  Dᵣ     =  {v} ± {dv} cm²/s  (especie reducida)",
                   "  Dᵣ     =  {v} ± {dv} cm²/s  (reduced species)"),
    "console_davg": ("  D_prom =  {v} ± {dv} cm²/s",
                     "  D_avg  =  {v} ± {dv} cm²/s"),

    # ── Publication export ────────────────────────────────────────────────
    "svg_question": ("  ¿Guardar además cada gráfico en formato vectorial (SVG, ideal para\n"
                     "  publicaciones y edición en Inkscape/Illustrator)?",
                     "  Also save every figure in vector format (SVG, ideal for\n"
                     "  publications and editing in Inkscape/Illustrator)?"),
    "svg_on":  ("  ✅ Se guardará PNG (300 dpi) + SVG de cada gráfico.",
                "  ✅ PNG (300 dpi) + SVG will be saved for every figure."),
    "svg_off": ("  ✅ Se guardará PNG (300 dpi) de cada gráfico.",
                "  ✅ PNG (300 dpi) will be saved for every figure."),

    # ── Experiment profile ────────────────────────────────────────────────
    "profile_found": ("  📋 Se encontró un perfil experimental guardado en esta carpeta:",
                      "  📋 A saved experiment profile was found in this folder:"),
    "profile_use_q": ("  ¿Usar estos parámetros (sin volver a ingresarlos)?",
                      "  Use these parameters (skip re-entering them)?"),
    "profile_reused": ("  ✅ Parámetros cargados del perfil.",
                       "  ✅ Parameters loaded from the profile."),
    "profile_saved": ("  💾 Perfil experimental guardado en:\n     {path}\n"
                      "     (la próxima vez podrá reutilizar estos parámetros)",
                      "  💾 Experiment profile saved to:\n     {path}\n"
                      "     (next time you will be able to reuse these parameters)"),
    "profile_err": ("  ⚠️  No se pudo leer el perfil ({exc}). Se pedirán los parámetros.",
                    "  ⚠️  Could not read the profile ({exc}). Parameters will be requested."),

    # ── Baseline reuse ────────────────────────────────────────────────────
    "reuse_baseline_q": ("  ¿Aplicar estos mismos potenciales de línea de base (P1–P4) a los archivos\n"
                         "  siguientes? Para cada uno solo deberá revisar y confirmar (o corregir).",
                         "  Apply these same baseline potentials (P1–P4) to the remaining files?\n"
                         "  For each one you will only review and confirm (or adjust)."),
    "reuse_note": ("  ↻  Línea de base reutilizada — revise la ventana y confirme o corrija.",
                   "  ↻  Baseline reused — review the window and confirm or adjust."),

    # ── Final ─────────────────────────────────────────────────────────────
    "done": ("  ✅ Análisis finalizado correctamente.",
             "  ✅ Analysis finished successfully."),
    "results_in": ("  📁 Resultados guardados en:\n     {path}",
                   "  📁 Results saved to:\n     {path}"),
    "press_close_n": ("  Presione ENTER para cerrar las {n} ventana(s) de gráficos abiertas…",
                      "  Press ENTER to close the {n} open plot window(s)…"),
    "press_end": ("  Presione ENTER para finalizar…", "  Press ENTER to finish…"),
    "interrupted": ("\n\n  ⛔ Programa interrumpido por el usuario.",
                    "\n\n  ⛔ Program interrupted by the user."),
}


def _t(key: str, **kw) -> str:
    """Return the message for `key` in the current language (LANG)."""
    s = MSG[key][0 if LANG == "es" else 1]
    return s.format(**kw) if kw else s


# ══════════════════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════

def _maximize_window(fig=None) -> None:
    """Maximizes the Tkinter window and readjusts figsize to the real DPI.

    Without this adjustment, on HiDPI screens (e.g. 150 % scaling on Windows)
    matplotlib scales the content producing an undesired 'zoom' effect.
    after(150 ms) waits for Tk to apply the geometry before re-reading the
    real window dimensions. If the backend is not TkAgg the block fails
    silently (try/except).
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


def _sep(title: str = "", width: int = 68) -> None:
    """Prints a divider line, optionally with a centered title."""
    if title:
        pad = width - len(title) - 2
        left, right = pad // 2, pad - pad // 2
        print(f"\n{'─' * left} {title} {'─' * right}")
    else:
        print("─" * width)


def _read_float(prompt: str, minimum: float = None, maximum: float = None) -> float:
    """Prompts for a float on the console with range validation.

    Repeats the question indefinitely until the value is convertible to
    float and lies within [minimum, maximum]. Both limits are optional.
    """
    while True:
        try:
            v = float(input(prompt))
            if minimum is not None and v < minimum:
                print()
                lim = "0" if minimum < 1e-3 else (str(int(minimum)) if minimum == int(minimum) else str(minimum))
                print(_t("err_gt", lim=lim))
                print()
                continue
            if maximum is not None and v > maximum:
                print()
                lim = str(int(maximum)) if maximum == int(maximum) else str(maximum)
                print(_t("err_leq", lim=lim))
                print()
                continue
            return v
        except ValueError:
            print()
            print(_t("err_valid_number"))
            print()


def _read_int(prompt: str, minimum: int = 1, maximum: int = None) -> int:
    """Prompts for an integer on the console with range validation."""
    while True:
        try:
            v = int(input(prompt))
            if v < minimum:
                print()
                print(_t("err_geq_int", lim=minimum))
                print()
                continue
            if maximum is not None and v > maximum:
                print()
                print(_t("err_leq_int", lim=maximum))
                print()
                continue
            return v
        except ValueError:
            print()
            print(_t("err_valid_int"))
            print()


def _ask_yes_no(prompt: str = None) -> bool:
    """Localized yes/no question. Accepts s/sí/si/y/yes and n/no."""
    if prompt is None:
        prompt = _t("yn_brackets")
    while True:
        r = input(prompt).strip().lower()
        if r in ("s", "si", "sí", "y", "yes"):
            return True
        if r in ("n", "no"):
            return False
        print()
        print(_t("err_yn"))
        print()


def _ask_yes_no_q(key: str, **kw) -> bool:
    """Localized yes/no question with the [Y/N] brackets on the same line."""
    return _ask_yes_no(_t(key, **kw) + _t("yn_brackets"))


def _fmt_plain(x: float, sig: int = 6) -> str:
    """Formats a number in plain decimal notation — never 'e' notation.

    Rounds to `sig` significant digits and trims trailing zeros:
    50000.0 → '50000', 12.5 → '12.5', 0.005 → '0.005'.
    """
    if not math.isfinite(x):
        return str(x)
    return np.format_float_positional(float(f"{x:.{sig}g}"), trim="-")


def _fmt_scan_rate(nu: float) -> str:
    """Formats a scan rate (V/s) as a plain-decimal 'X mV/s' string."""
    return f"{_fmt_plain(nu * 1000)} mV/s"


def _fmt_sci(x: float, dec: int = 2) -> str:
    """Formats a float in scientific notation with Unicode superscripts.

    Example: _fmt_sci(2.88e-6) → '2.88×10⁻⁶'
    `dec` sets the number of decimals of the mantissa (default 2).
    Returns str(x) if x is 0 or not finite.
    """
    if x == 0 or not math.isfinite(x):
        return str(x)
    e = int(math.floor(math.log10(abs(x))))
    m = x / 10**e
    sup = "".join("⁰¹²³⁴⁵⁶⁷⁸⁹"[int(d)] for d in str(abs(e)))
    if e < 0:
        sup = "⁻" + sup
    return f"{m:.{dec}f}×10{sup}"


def _info_box(fig, txt: str, *, fc: str = "#E3F2FD", ec: str = "#1565C0") -> None:
    """Uniform instruction box in the upper-left corner.

    All interactive plots use the same style for visual consistency.
    """
    fig.text(0.02, 0.97, txt,
             ha="left", va="top", fontsize=11,
             bbox=dict(boxstyle="round,pad=0.5", fc=fc, ec=ec, alpha=0.95),
             multialignment="left")


def _sci_fmt_ax(ax) -> None:
    """Applies ×10ⁿ scientific notation to the Y axis of the given plot.

    Uses matplotlib's ScalarFormatter(useMathText=True), which renders the
    multiplier as ×10⁻⁶ instead of the default "1e-6".
    Works both on screen and when saving the PNG with savefig.
    """
    from matplotlib.ticker import ScalarFormatter
    sf = ScalarFormatter(useOffset=True, useMathText=True)
    sf.set_scientific(True)
    sf.set_powerlimits((0, 0))
    ax.yaxis.set_major_formatter(sf)


_FIG_CAPTION = ""   # experiment recap added to every exported figure


def _set_fig_caption(params: dict) -> None:
    """Builds the experiment caption (n, A, C, T, RE) shown on every figure.

    Called once after the experimental parameters are known; from then on
    _save_fig stamps the caption on each exported figure, so the PNG/SVG
    files are self-describing and nearly report-ready.
    """
    global _FIG_CAPTION
    parts = []
    if params.get("A"):
        parts.append(f"A = {_fmt_sci(params['A'])} cm²")
    parts.append(f"C = {_fmt_sci(params['C'])} mol/cm³")
    parts.append(f"n = {params['n']}")
    parts.append(f"T = {params['T']:.2f} K")
    parts.append(f"RE: {params['ref_plot']['label']}")
    _FIG_CAPTION = "   ·   ".join(parts)


def _save_fig(fig, out_dir: str, fname_png: str) -> None:
    """Saves a figure as PNG at publication DPI and, optionally, as SVG.

    All figures of the program go through this helper so that the export
    settings (_SAVE_DPI, SAVE_SVG) apply uniformly. If the experiment
    caption is set (see _set_fig_caption) it is stamped once per figure.
    """
    if _FIG_CAPTION and not getattr(fig, "_cv_caption_added", False):
        fig.text(0.995, 0.995, _FIG_CAPTION,
                 ha="right", va="top", fontsize=7.5, color="#555555")
        fig._cv_caption_added = True
    path = os.path.join(out_dir, fname_png)
    fig.savefig(path, dpi=_SAVE_DPI, bbox_inches="tight")
    if SAVE_SVG:
        fig.savefig(os.path.splitext(path)[0] + ".svg", bbox_inches="tight")


# ── Flow control: progress bar + warning-aware checkpoints ────────────────
# The screen is never cleared and ENTER is not requested between sections:
# the matplotlib windows already pause the flow naturally and the console
# history stays scrollable. A checkpoint only stops (with a recap) when
# warnings were recorded during the stage, so nothing important is missed
# while the program advances on its own.

_TOTAL_STEPS = 11          # user-facing steps 1–11 (see main())
_STAGE_WARNINGS: list = []   # warnings of the current stage (checkpoint recap)
_SKIPPED_FILES:  list = []   # (file, reason) for the final skipped-files recap


def _step(n: int, title: str) -> None:
    """Prints the progress bar ("Paso n de N") and the section header."""
    bar = "■" * n + "□" * (_TOTAL_STEPS - n)
    print(f"\n  [{bar}]  {_t('step_of', n=n, total=_TOTAL_STEPS)}")
    _sep(title)


def _warn_text(msg: str) -> None:
    """Prints a warning and records it for the stage checkpoint recap."""
    print(msg)
    _STAGE_WARNINGS.append(msg)


def _warn(key: str, **kw) -> None:
    """Localized wrapper of _warn_text (key from MSG)."""
    _warn_text(_t(key, **kw))


def _clear_stage_warnings() -> None:
    """Discards the warnings of the current stage (e.g. before a re-fit)."""
    _STAGE_WARNINGS.clear()


def _note_skipped(name: str, reason: str) -> None:
    """Registers a skipped file for the final recap."""
    _SKIPPED_FILES.append((name, reason))


def _checkpoint() -> None:
    """Stage boundary: pauses ONLY if warnings were recorded in the stage.

    Replaces the old pause-and-clear behaviour: when a stage finished
    without warnings the flow continues silently; otherwise the warnings
    are re-listed and an ENTER is requested so they cannot be missed.
    """
    if not _STAGE_WARNINGS:
        return
    print()
    _sep()
    print(_t("warn_recap"))
    print()
    for m in _STAGE_WARNINGS:
        print(m)
    _sep()
    input(_t("pause"))
    _clear_stage_warnings()


def _print_params_summary(params: dict) -> None:
    """Persistent recap of the experimental parameters (with units).

    Printed right after the parameters are entered and again at the start
    of each analysis stage, so the user never loses context.
    """
    rows = [
        (_t("params_lbl_A"),   f"{_fmt_sci(params['A'])} cm²"),
        (_t("params_lbl_C"),   f"{_fmt_sci(params['C'])} mol/cm³"),
        (_t("params_lbl_n"),   f"{params['n']}"),
        (_t("params_lbl_T"),   f"{params['T']:.2f} K"),
        (_t("params_lbl_ref"), params["ref"]["label"]),
    ]
    if params.get("offset_V", 0.0) != 0.0:
        rows.append((_t("params_lbl_conv"),
                     f"→ {params['ref_plot']['label']}  "
                     f"(offset {params['offset_V']:+.5f} V)"))
    lw = max(len(lbl) for lbl, _ in rows)
    print()
    _sep(_t("params_box_title"), width=60)
    for lbl, val in rows:
        print(f"    {lbl:<{lw}} : {val}")
    print("─" * 60)


# ══════════════════════════════════════════════════════════════════════════
# SETUP AND STEPS 1–2 — LANGUAGE, POTENTIOSTAT, FILES AND OUTPUT FOLDER
# ══════════════════════════════════════════════════════════════════════════

def select_language() -> None:
    """Section 0.1. Asks the working language and sets the global LANG.

    This prompt itself is intentionally bilingual.
    """
    global LANG
    _sep("0.1  IDIOMA / LANGUAGE 🌐")
    print()
    print("    1) Español")
    print("    2) English")
    print()
    while True:
        op = input("  Elija una opción / Choose an option [1 | 2]: ").strip()
        if op == "1":
            LANG = "es"
            print()
            print("  ✅ Idioma seleccionado: Español")
            return
        if op == "2":
            LANG = "en"
            print()
            print("  ✅ Selected language: English")
            return
        print()
        print("  ⚠️  Opción inválida / Invalid option.")
        print()


def select_potentiostat() -> str:
    """Section 0.2. Asks which potentiostat the data comes from.

    Returns "gamry" or "autolab".
    """
    _sep(_t("sec_pstat"))
    print()
    print(_t("pstat_intro"))
    print()
    print(_t("pstat_opt1"))
    print(_t("pstat_opt2"))
    print()
    while True:
        op = input(_t("pstat_prompt")).strip()
        if op == "1":
            print()
            print(_t("pstat_ok", name="Gamry (.DTA)"))
            return "gamry"
        if op == "2":
            print()
            print(_t("pstat_ok", name="Autolab (.txt / .csv)"))
            return "autolab"
        print()
        print(_t("err_invalid_option"))
        print()


# File patterns per potentiostat. sorted(set(...)) avoids duplicates on
# case-insensitive file systems (e.g. Windows).
_PSTAT_PATTERNS = {
    "gamry":   ("*.DTA", "*.dta"),
    "autolab": ("*.txt", "*.TXT", "*.csv", "*.CSV"),
}
_PSTAT_EXT_LABEL = {
    "gamry":   ".DTA",
    "autolab": ".txt / .csv",
}


def select_files(pstat: str) -> tuple:
    """Step 1. Asks for a folder and returns (folder, list_of_file_paths).

    Searches for the file patterns of the selected potentiostat
    (case-insensitive) and sorts them alphabetically to guarantee a
    reproducible order.
    """
    ext = _PSTAT_EXT_LABEL[pstat]
    _step(1, _t("sec_files"))
    print()
    print(_t("files_intro", ext=ext))
    print()
    while True:
        folder = input(_t("files_path_prompt", ext=ext)).strip().strip('"').strip("'")
        folder = os.path.expanduser(folder)
        if not os.path.isdir(folder):
            print()
            print(_t("err_path"))
            print()
            continue
        files = sorted(set(
            f for pat in _PSTAT_PATTERNS[pstat]
            for f in glob.glob(os.path.join(folder, pat))
        ))
        if not files:
            print()
            print(_t("err_no_files", ext=ext))
            print()
            continue
        print(_t("files_found", n=len(files)))
        print()
        for i, a in enumerate(files, 1):
            nu_str = ""
            if pstat == "gamry":
                # Cheap header peek: shows ν next to each file so the user
                # can map file ↔ scan rate at a glance. Autolab exports do
                # not carry ν as metadata, so no peek is possible there.
                try:
                    nu_str = f"    ν = {_fmt_scan_rate(_read_gamry_scanrate(a))}"
                except Exception:
                    pass
            print(f"     {i:2d}. {os.path.basename(a):<44}{nu_str}")
        return folder, files


def select_output_folder(input_folder: str) -> tuple:
    """Step 2. Asks where to save the results and in which format.

    By default creates a results subfolder inside the input folder.
    Returns (folder_path, fmt) where fmt is 'xlsx' or 'csv'.
    """
    _step(2, _t("sec_outdir"))
    print()
    default = os.path.join(input_folder, _t("default_outdir_name"))
    print(_t("outdir_default", path=default))
    print()
    path = input(_t("outdir_prompt")).strip().strip('"').strip("'")
    path = os.path.expanduser(path) if path else default
    os.makedirs(path, exist_ok=True)
    print()
    print(_t("outdir_saved", path=path))
    print()
    print(_t("fmt_title"))
    print()
    print(_t("fmt_opt1"))
    print(_t("fmt_opt2"))
    print()
    while True:
        fmt_op = input(_t("fmt_choose")).strip()
        if fmt_op in ("", "1"):
            fmt = "xlsx"
            print()
            print(_t("fmt_ok_xlsx"))
            break
        if fmt_op == "2":
            fmt = "csv"
            print()
            print(_t("fmt_ok_csv"))
            break
        print()
        print(_t("err_invalid_option"))
        print()
    print()
    global SAVE_SVG
    SAVE_SVG = _ask_yes_no_q("svg_question")
    print()
    print(_t("svg_on") if SAVE_SVG else _t("svg_off"))
    return path, fmt


# ══════════════════════════════════════════════════════════════════════════
# STEP 3 — EXPERIMENTAL PARAMETERS
# ══════════════════════════════════════════════════════════════════════════

def _ask_area() -> float:
    """Step 3.1. Asks for the working electrode area in cm².

    Accepts four input forms: area in cm², area in mm², radius (mm or cm)
    and diameter (mm or cm). Always returns the area in cm².
    """
    _sep(_t("sec_area"))
    print()
    print(_t("area_opt1"))
    print(_t("area_opt2"))
    print(_t("area_opt3"))
    print(_t("area_opt4"))
    while True:
        print()
        op = input(_t("choose_1234")).strip()
        if op == "1":
            print()
            return _read_float(_t("area_prompt_cm2"), minimum=1e-10)
        if op == "2":
            print()
            A_mm2 = _read_float(_t("area_prompt_mm2"), minimum=1e-10)
            A = A_mm2 * 1e-2
            print()
            print(_t("area_result", a_fmt=_fmt_sci(A)))
            print()
            return A
        if op in ("3", "4"):
            dim = _t("radius_word") if op == "3" else _t("diameter_word")
            print()
            print(_t("dim_units_title", dim=dim))
            print()
            print(_t("unit_mm"))
            print(_t("unit_cm"))
            print()
            u = input(_t("choose_unit_12")).strip()
            while u not in ("1", "2"):
                print()
                print(_t("err_invalid_option"))
                print()
                u = input(_t("choose_unit_12")).strip()
            print()
            unit_str = "mm" if u == "1" else "cm"
            if op == "4" and u == "1":
                print(_t("diam_hint"))
                print()
            val = _read_float(_t("dim_prompt", dim=dim, unit=unit_str), minimum=1e-6)
            val_cm = val / 10.0 if u == "1" else val
            r_cm = val_cm if op == "3" else val_cm / 2.0
            A = np.pi * r_cm ** 2
            print()
            print(_t("area_result", a_fmt=_fmt_sci(A)))
            print()
            return A
        print()
        print(_t("err_invalid_option"))


def _ask_concentration() -> float:
    """Step 3.2. Asks for the redox species concentration.

    Accepts nM, µM, mM or M. Returns the value in mol/cm³
    (unit consistent with the internal system: cm, A, s).
    """
    _sep(_t("sec_conc"))
    print()
    print(_t("conc_units_title"))
    print()
    print("    1) nM")
    print("    2) µM")
    print("    3) mM")
    print("    4) M")
    while True:
        print()
        u = input(_t("choose_1234")).strip()
        if u not in ("1", "2", "3", "4"):
            print()
            print(_t("err_invalid_option"))
            continue
        unames = {"1": "nM", "2": "µM", "3": "mM", "4": "M"}
        print()
        val = _read_float(_t("conc_prompt", u=unames[u]), minimum=1e-15)
        factors = {"1": 1e-9 / 1e3, "2": 1e-6 / 1e3, "3": 1e-3 / 1e3, "4": 1.0 / 1e3}
        C = val * factors[u]
        print()
        print(_t("conc_result", c_fmt=_fmt_sci(C)))
        print()
        return C


def _ask_n() -> int:
    """Step 3.3. Asks for the number of electrons transferred (n ≥ 1)."""
    _sep(_t("sec_n"))
    print()
    n = _read_int(_t("n_prompt"), minimum=1)
    print()
    return n


def _ask_temperature() -> float:
    """Step 3.4. Asks for the temperature in K, °C or °F.

    Always returns kelvin; conversions are echoed so the user can verify.
    """
    _sep(_t("sec_T"))
    print()
    print(_t("T_units_title"))
    print()
    print(_t("T_opt1"))
    print(_t("T_opt2"))
    print(_t("T_opt3"))
    while True:
        print()
        u = input(_t("choose_unit_123")).strip()
        if u == "1":
            print()
            return _read_float(_t("T_prompt_K"), minimum=1e-6)
        if u == "2":
            print()
            Tc = _read_float(_t("T_prompt_C"), minimum=-273.14)
            T  = Tc + 273.15
            print()
            print(_t("T_conv", orig=f"{Tc:.1f} °C", tk=T))
            print()
            return T
        if u == "3":
            print()
            Tf = _read_float(_t("T_prompt_F"), minimum=-459.66)
            T  = (Tf - 32) * 5 / 9 + 273.15
            print()
            print(_t("T_conv", orig=f"{Tf:.1f} °F", tk=T))
            print()
            return T
        print()
        print(_t("err_invalid_option"))


def _ask_reference(T: float = 298.15) -> dict:
    """Step 3.5. Asks for the reference electrode and returns its potential vs. SHE.

    The parameter T (in K) is used to compute the Nernst slope of the RHE:
        E(RHE) = −(RT/F)·ln(10)·pH
    instead of the fixed 0.05916 V factor (valid only at 25 °C).

    Returns a dict with 'name', 'label' and 'E_vs_SHE' (in V).
    """
    _sep(_t("sec_ref"))
    print()

    menu_rows = [
        ("1",  "Standard hydrogen electrode (SHE)",    "E = 0.000 V vs. SHE"),
        ("2",  "Normal hydrogen electrode (NHE)",       "E ≈ 0.000 V vs. SHE"),
        ("3",  "Reversible hydrogen electrode (RHE)",   "E = −0.05916·pH  (25 °C)"),
        ("4",  "Saturated calomel electrode (SCE)",     "E = +0.241 V vs. SHE"),
        ("5",  "Copper–copper(II) sulfate (CSE)",       "E = +0.314 V vs. SHE"),
        ("6",  _t("ref_row6"),                          "E = +0.197 V vs. SHE"),
        ("7",  "Ag/AgCl (3.0 M KCl)",                  "E = +0.22249 V vs. SHE"),
        ("8",  _t("ref_row8"),                          "E = +0.640 V vs. SHE"),
        ("9",  "Hg/Hg₂SO₄ (0.5 M H₂SO₄, MSE)",      "E = +0.680 V vs. SHE"),
        ("10", _t("ref_row10"),                         ""),
    ]

    print(_t("ref_select_title"))
    print()
    max_desc = max(len(d) for _, d, _ in menu_rows)
    for key, desc, pot in menu_rows:
        suffix = f"  [{pot}]" if pot else ""
        print(f"    {key:>2}) {desc:<{max_desc}}{suffix}")
    print()
    print(_t("ref_default_note"))
    print()
    while True:
        choice = input(_t("ref_option_prompt")).strip()
        if choice == "":
            choice = "7"

        if choice not in REF_ELECTRODES:
            print()
            print(_t("err_ref_option"))
            print()
            continue

        name, label, E_vs_SHE, requires_pH = REF_ELECTRODES[choice]

        if requires_pH:
            pH = _read_float(_t("ref_ph_prompt"), minimum=0.0, maximum=14.0)
            # Nernst slope at the real temperature: (RT/F)·ln(10)
            E_vs_SHE = -(R * T / F) * 2.302585 * pH
            label = f"RHE (pH {pH:.2f}, {T:.1f} K)"
            print(_t("ref_rhe_result", e=E_vs_SHE))

        elif choice == "10":
            name     = input(_t("ref_other_name")).strip() or "ref"
            E_vs_SHE = _read_float(_t("ref_other_pot"))
            label    = f"{name} (E = {E_vs_SHE:+.4f} V vs. SHE)"

        print()
        print(_t("ref_selected", lab=label, e=E_vs_SHE))
        return {"name": name, "label": label, "E_vs_SHE": E_vs_SHE}


def _ask_reference_conversion(ref_exp: dict, T: float = 298.15) -> tuple:
    """Step 3.6. Optional conversion of the potential scale to another RE.

    The experimental temperature T is propagated so that an RHE chosen as
    TARGET electrode uses the correct Nernst slope.
    """
    _sep(_t("sec_conv"))
    print()
    print(_t("conv_exp", lab=ref_exp["label"]))
    print()
    if _ask_yes_no_q("conv_question"):
        print(_t("conv_dest_title"))
        ref_plot = _ask_reference(T=T)
        offset   = ref_exp["E_vs_SHE"] - ref_plot["E_vs_SHE"]
        print(_t("conv_active", a=ref_exp["label"], b=ref_plot["label"], off=offset))
        return ref_plot, offset
    return ref_exp, 0.0


PROFILE_FILENAME = "cv_profile.json"


def _load_profile(input_folder: str):
    """Tries to load a saved experiment profile from the input folder.

    Returns the params dict if the user accepts it, otherwise None.
    """
    path = os.path.join(input_folder, PROFILE_FILENAME)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as fh:
            p = json.load(fh)
        params = {
            "A":         float(p["A"]),
            "C":         float(p["C"]),
            "n":         int(p["n"]),
            "T":         float(p["T"]),
            "ref":       dict(p["ref"]),
            "ref_plot":  dict(p["ref_plot"]),
            "offset_V":  float(p["offset_V"]),
        }
        params["reference"] = params["ref_plot"]["label"]
    except (KeyError, ValueError, TypeError, json.JSONDecodeError) as exc:
        print()
        print(_t("profile_err", exc=exc))
        return None
    print()
    print(_t("profile_found"))
    print()
    print(f"     n = {params['n']}   A = {_fmt_sci(params['A'])} cm²   "
          f"C = {_fmt_sci(params['C'])} mol/cm³   T = {params['T']:.2f} K")
    print(f"     RE: {params['ref']['label']}", end="")
    if params["offset_V"] != 0.0:
        print(f"  →  {params['ref_plot']['label']}  (offset {params['offset_V']:+.5f} V)")
    else:
        print()
    print()
    if _ask_yes_no_q("profile_use_q"):
        print(_t("profile_reused"))
        return params
    return None


def _save_profile(params: dict, input_folder: str) -> None:
    """Saves the experimental parameters next to the data files so the next
    run on the same dataset can reuse them with a single keystroke."""
    path = os.path.join(input_folder, PROFILE_FILENAME)
    payload = {k: params[k] for k in ("A", "C", "n", "T", "ref", "ref_plot", "offset_V")}
    try:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
        print()
        print(_t("profile_saved", path=path))
    except OSError:
        pass   # a read-only data folder must not abort the analysis


def ask_parameters(input_folder: str = None) -> dict:
    """Step 3. Collects all the experimental parameters from the user.

    If a profile (cv_profile.json) exists in the input folder, offers to
    reuse it. After manual entry, a recap is shown and any single value
    can be corrected before confirming; the confirmed parameters are then
    saved as a profile for future runs.

    The order is deliberate: the temperature (T) is asked before the
    reference electrode so that the RHE calculation uses the correct T.

    Returns a dict with A, C, n, T, ref, ref_plot, offset_V, reference.
    """
    _step(3, _t("sec_params"))
    if input_folder:
        params = _load_profile(input_folder)
        if params is not None:
            return params
    A   = _ask_area()
    C   = _ask_concentration()
    n   = _ask_n()
    T   = _ask_temperature()
    ref = _ask_reference(T)
    ref_plot, offset = _ask_reference_conversion(ref, T)

    params = {
        "A":         A,
        "C":         C,
        "n":         n,
        "T":         T,
        "ref":       ref,
        "ref_plot":  ref_plot,
        "offset_V":  offset,
        "reference": ref_plot["label"],
    }

    # Confirmation loop: the recap is shown and any single value can be
    # corrected without restarting the program (a typo here would otherwise
    # propagate to every result).
    while True:
        _print_params_summary(params)
        print()
        if _ask_yes_no_q("params_confirm_q"):
            break
        print()
        print(_t("params_edit_title"))
        print()
        print(_t("params_edit_opts"))
        print()
        op = input(_t("choose_12345")).strip()
        if op == "1":
            params["A"] = _ask_area()
        elif op == "2":
            params["C"] = _ask_concentration()
        elif op == "3":
            params["n"] = _ask_n()
        elif op == "4":
            params["T"] = _ask_temperature()
            if "RHE" in params["ref"]["label"]:
                print()
                print(_t("params_T_rhe_note"))
        elif op == "5":
            params["ref"] = _ask_reference(params["T"])
            params["ref_plot"], params["offset_V"] = \
                _ask_reference_conversion(params["ref"], params["T"])
            params["reference"] = params["ref_plot"]["label"]
        else:
            print()
            print(_t("err_invalid_option"))

    if input_folder:
        _save_profile(params, input_folder)
    return params


# ══════════════════════════════════════════════════════════════════════════
# STEP 4 — DATA FILE READERS (GAMRY AND AUTOLAB)
# ══════════════════════════════════════════════════════════════════════════

def _read_gamry_curves(path: str) -> dict:
    """Reads all the cycles of a Gamry .DTA file.

    Data line format (tab separated):
        [0]=''  [1]=Pt  [2]=T  [3]=Vf(V)  [4]=Im(A)  ...

    Each cycle is preceded by a 'CURVE{N}\\t...' line followed by 2 header
    lines that are skipped. Data rows accumulate until the next CURVE marker
    or the end of the file.

    Returns {cycle_number: DataFrame(Vf[V], Im[A])}.
    """
    curves: dict  = {}
    current_cycle = None
    skip_headers  = 0
    rows: list    = []

    with open(path, encoding="latin-1", errors="replace") as fh:
        for line in fh:
            line = line.rstrip("\r\n")

            m = re.match(r"^CURVE(\d+)\t", line)
            if m:
                if current_cycle is not None and rows:
                    arr = np.array(rows, dtype=float)
                    curves[current_cycle] = pd.DataFrame(
                        {"Vf": arr[:, 0], "Im": arr[:, 1]}
                    )
                current_cycle = int(m.group(1))
                skip_headers  = 2
                rows          = []
                continue

            if current_cycle is None:
                continue
            if skip_headers > 0:
                skip_headers -= 1
                continue

            parts = line.split("\t")
            if len(parts) < 5:
                continue
            try:
                potential = float(parts[3])
                current   = float(parts[4])
                rows.append((potential, current))
            except ValueError:
                continue

    if current_cycle is not None and rows:
        arr = np.array(rows, dtype=float)
        curves[current_cycle] = pd.DataFrame({"Vf": arr[:, 0], "Im": arr[:, 1]})

    return curves


def _read_gamry_scanrate(path: str) -> float:
    """Reads the scan rate from the .DTA header.

    The SCANRATE line contains the unrounded value in V/s or mV/s.
    Returns the value in V/s with full float precision.
    """
    with open(path, encoding="latin-1", errors="replace") as fh:
        for line in fh:
            if line.startswith("SCANRATE"):
                parts = line.split("\t")
                value = float(parts[2].strip())
                desc  = parts[3].strip() if len(parts) > 3 else ""
                return value / 1000.0 if "mV/s" in desc else value
    raise ValueError(_t("scanrate_missing", name=os.path.basename(path)))


def _cycle_bounds_from_reversals(V: np.ndarray) -> list:
    """Splits a potential trace into full CV cycles using sweep reversals.

    A cycle = forward sweep + return sweep, so a new cycle starts at every
    SECOND reversal of the sweep direction. Used as a fallback for Autolab
    exports that do not include a 'Scan' column.

    Returns a list of (start, end) index pairs.
    """
    dV = np.diff(V)
    k  = max(1, min(5, len(dV)))
    dVs = np.convolve(dV, np.ones(k) / k, mode="same")
    sg = np.sign(dVs)
    revs = [i for i in range(1, len(sg))
            if sg[i] != 0 and sg[i - 1] != 0 and sg[i] != sg[i - 1]]
    if len(revs) < 2:
        return [(0, len(V))]
    bounds, start = [], 0
    for b in revs[1::2]:           # every second reversal = end of a cycle
        if b - start > 10:
            bounds.append((start, b))
            start = b
    if len(V) - start > 10:
        bounds.append((start, len(V)))
    return bounds or [(0, len(V))]


def _read_autolab_file(path: str) -> tuple:
    """Reads an Autolab / NOVA CV export (.txt or .csv).

    Expected columns (names matched case-insensitively, by substring):
        'Potential applied (V)', 'Time (s)', 'WE(1).Current (A)',
        'WE(1).Potential (V)', 'Scan', 'Index', ...

    Behaviour:
      · Delimiter auto-detection: ',' (decimal '.'), ';' (decimal ','), tab.
      · Potential: prefers the measured 'WE(1).Potential'; falls back to
        'Potential applied'.
      · Cycles: grouped by the 'Scan' column when present; otherwise the
        trace is split at sweep reversals (one cycle = two reversals).
      · Scan rate: NOVA exports do not store ν as metadata, so it is
        estimated as median(|dE/dt|) from the applied-potential staircase.

    Returns (curves, nu_est) where curves = {cycle: DataFrame(Vf, Im)} and
    nu_est is in V/s (or None if it could not be estimated).
    """
    # ── Delimiter sniffing from the header line ──────────────────────────
    with open(path, encoding="utf-8-sig", errors="replace") as fh:
        header = fh.readline()
    if header.count(";") > 0 and header.count(";") >= header.count(","):
        sep, dec = ";", ","
    elif header.count("\t") > max(header.count(","), header.count(";")):
        sep, dec = "\t", "."
    else:
        sep, dec = ",", "."

    df = pd.read_csv(path, sep=sep, decimal=dec,
                     encoding="utf-8-sig", engine="python")
    df.columns = [str(c).strip() for c in df.columns]
    lower = {c.lower(): c for c in df.columns}

    def find(*subs, exclude=()):
        for cl, orig in lower.items():
            if all(s in cl for s in subs) and not any(e in cl for e in exclude):
                return orig
        return None

    col_Vm   = find("we(", "potential")          # measured WE potential
    col_Vapp = find("potential applied")         # applied (staircase) potential
    col_I    = find("we(", "current") or find("current (a)") or find("current(a)")
    col_t    = find("time")
    col_scan = find("scan", exclude=("rate",))

    col_V = col_Vm or col_Vapp
    if col_V is None or col_I is None:
        raise ValueError(_t("autolab_cols_err"))

    for c in {col_V, col_Vapp, col_I, col_t} - {None}:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=[col_V, col_I]).reset_index(drop=True)

    # ── Scan rate estimate from |dE/dt| (median is robust to reversals) ──
    nu_est = None
    if col_t is not None and len(df) > 5:
        V_sr = (df[col_Vapp] if col_Vapp else df[col_V]).values
        t    = df[col_t].values
        dV, dt = np.abs(np.diff(V_sr)), np.diff(t)
        ok = np.isfinite(dV) & np.isfinite(dt) & (dt > 0)
        if ok.sum() >= 5:
            nu_est = float(np.median(dV[ok] / dt[ok]))

    # ── Split into cycles ─────────────────────────────────────────────────
    curves = {}
    if col_scan is not None:
        scans = pd.to_numeric(df[col_scan], errors="coerce")
        for k, (s, g) in enumerate(df.groupby(scans, sort=True), start=1):
            if len(g) < 10:
                continue
            key = int(s) if float(s).is_integer() else k
            curves[key] = pd.DataFrame(
                {"Vf": g[col_V].to_numpy(), "Im": g[col_I].to_numpy()}
            )
    else:
        V_all = df[col_V].to_numpy()
        I_all = df[col_I].to_numpy()
        for k, (a, b) in enumerate(_cycle_bounds_from_reversals(V_all), start=1):
            curves[k] = pd.DataFrame({"Vf": V_all[a:b], "Im": I_all[a:b]})

    return curves, nu_est


def _confirm_autolab_scanrate(name: str, nu_est: float) -> float:
    """Shows the estimated ν for an Autolab file and asks for confirmation.

    ENTER accepts the estimate; otherwise the user types the value in mV/s.
    If no estimate is available, the value must be entered manually.
    Returns ν in V/s.
    """
    if nu_est is not None:
        while True:
            r = input(_t("autolab_nu_prompt",
                         nu=_fmt_plain(nu_est * 1000))).strip().replace(",", ".")
            if r == "":
                return nu_est
            try:
                v = float(r)
                if v > 0:
                    return v / 1000.0
            except ValueError:
                pass
            print()
            print(_t("err_valid_number"))
            print()
    return _read_float(_t("autolab_nu_manual"), minimum=1e-9) / 1000.0


def read_all_files(files: list, pstat: str) -> list:
    """Step 4. Reads every data file with the reader of the selected
    potentiostat and returns a list of records sorted by scan rate:
        [{"name", "nu" (V/s), "curves" {cycle: DataFrame}}, ...]
    """
    _step(4, _t("sec_read", pstat="Gamry" if pstat == "gamry" else "Autolab"))
    print()
    if pstat == "autolab":
        print(_t("autolab_nu_note"))
        print()
    CN, CV, CC = 44, 20, 7   # column widths: File, Scan rate, Cycles
    print(f"  {_t('read_col_file'):<{CN}}  {'ν (mV/s) | ν (V/s)':<{CV}}  {_t('read_col_cycles')}")
    print(f"  {'-'*CN}  {'-'*CV}  {'-'*CC}")
    records = []

    for path in files:
        name = os.path.basename(path)
        try:
            if pstat == "gamry":
                nu     = _read_gamry_scanrate(path)
                curves = _read_gamry_curves(path)
            else:
                curves, nu_est = _read_autolab_file(path)
                if not curves:
                    _warn("read_no_cycles", name=name)
                    _note_skipped(name, _t("skip_reason_nocycles"))
                    continue
                print(f"  📄 {name}")
                nu = _confirm_autolab_scanrate(name, nu_est)
            if not curves:
                _warn("read_no_cycles", name=name)
                _note_skipped(name, _t("skip_reason_nocycles"))
                continue
            records.append({"name": name, "nu": nu, "curves": curves})
            nu_str = f"{_fmt_plain(nu * 1000)} | {_fmt_plain(nu)}"
            nc     = max(curves.keys())
            print(f"  ✅ {name:<{CN}}  {nu_str:<{CV}}  {nc} {_t('read_cycles_suffix')}")
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            _warn_text(f"  ⚠️  {name}: {exc}")
            _note_skipped(name, _t("skip_reason_readerr", exc=exc))

    if not records:
        raise RuntimeError(_t("read_none_err"))

    records.sort(key=lambda r: r["nu"])
    return records


# ══════════════════════════════════════════════════════════════════════════
# STEP 5 — CYCLE SELECTION
# ══════════════════════════════════════════════════════════════════════════

def select_cycle(records: list) -> int:
    """Step 5. Asks which cycle to analyze.

    The valid range is 1 .. min(max cycle of each file), so the chosen
    cycle is guaranteed to exist in every file. If only one cycle is
    available in every file, it is selected automatically.
    """
    _step(5, _t("sec_cycle"))
    print()
    max_cycles = min(max(r["curves"].keys()) for r in records)
    if max_cycles == 1:
        print(_t("cycle_auto"))
        return 1
    print(_t("cycles_avail", m=max_cycles))
    print()
    return _read_int(_t("cycle_prompt", m=max_cycles), minimum=1, maximum=max_cycles)


# ══════════════════════════════════════════════════════════════════════════
# PEAK DETECTION (internal helpers, used by steps 6–7)
# ══════════════════════════════════════════════════════════════════════════

def _find_reversal(Vf: np.ndarray) -> int:
    """Detects the index of the reversal (vertex) potential of the CV.

    Smooths the derivative of Vf with a 5-point moving window and looks for
    the first sign change, which corresponds to the moment the sweep reverses
    direction. As a fallback it uses the index of maximum displacement from
    the initial potential.

    Note: for CVs with very few points (< 20), the 5-point smoothing could
    shift the vertex by 1-2 indices. In practice the data files contain
    several hundred points per cycle.
    """
    dV = np.diff(Vf)
    ks = min(5, len(dV))
    dVs = np.convolve(dV, np.ones(ks) / ks, mode="same")
    sign = np.sign(dVs)
    for i in range(1, len(sign)):
        if sign[i] != 0 and sign[i - 1] != 0 and sign[i] != sign[i - 1]:
            return i
    return int(np.argmax(np.abs(Vf - Vf[0])))


def detect_peaks(df: pd.DataFrame, order: int = 10) -> tuple:
    """Detects the anodic and cathodic faradaic peaks.

    Both searches run inside the [_PEAK_START, _PEAK_END] window of their
    half-cycle, and both use scipy.signal.find_peaks with a prominence
    threshold (3 % of the window range) first — robust to noise — falling
    back to the original local-extremum search (argrelextrema) if no
    prominent peak exists, so behaviour never degrades.

    Anodic peak (forward sweep):
        The FIRST prominent maximum. Taking the first (not the largest)
        avoids confusing the peak with the capacitive current that grows
        monotonically towards the anodic limit.

    Cathodic peak (return sweep):
        The first SIGNIFICANT minimum, i.e. one whose current is
        ≤ _PEAK_THRESHOLD × the absolute minimum of the window. The 50 %
        depth threshold discards small noise/capacitive dips and selects
        the real peak regardless of whether the whole return current is
        negative (typical at high scan rate). If nothing qualifies, the
        absolute minimum of a narrowed window is used.

    Returns:
        (Epa_V, Epc_V, idx_a, idx_c) — peak potentials (raw scale, no
        offset) and their row indices in df.
    """
    Vf  = df["Vf"].values
    Im  = df["Im"].values
    N   = len(df)
    rev = _find_reversal(Vf)
    rev = max(3, min(rev, N - 4))

    # ── Anodic peak: first prominent maximum in [10 %, 80 %] of the forward sweep ──
    # scipy.signal.find_peaks with a prominence threshold (3 % of the window
    # range) is more robust to noise than a bare local-extremum search. The
    # original argrelextrema heuristic is kept as a fallback so that the
    # behaviour never degrades on data where no prominent peak is found.
    fwd_n = rev + 1
    f0 = max(int(fwd_n * _PEAK_START), 2)
    f1 = min(int(fwd_n * _PEAK_END), fwd_n - 2)
    Im_f = Im[f0:f1]
    prom_f = 0.03 * (float(np.ptp(Im_f)) or 1.0)
    pk_f, _props = find_peaks(Im_f, prominence=prom_f)
    if len(pk_f) > 0:
        idx_a = f0 + int(pk_f[0])
    else:
        lm_f = argrelextrema(Im_f, np.greater, order=order)[0]
        if len(lm_f) == 0:
            lm_f = argrelextrema(Im_f, np.greater, order=max(3, order // 2))[0]
        idx_a = f0 + (lm_f[0] if len(lm_f) > 0 else int(np.argmax(Im_f)))

    # ── Cathodic peak: first SIGNIFICANT local minimum in [10 %, 80 %] of the return ──
    ret_n = N - rev
    r0 = rev + max(int(ret_n * _PEAK_START), 2)
    r1 = rev + min(int(ret_n * _PEAK_END), ret_n - 2)
    Im_r = Im[r0:r1]
    abs_min   = Im_r.min()
    threshold = abs_min * _PEAK_THRESHOLD

    # Prominent minima first (find_peaks on the inverted signal), then the
    # original local-extremum search as fallback.
    pk_r, _props = find_peaks(-Im_r, prominence=0.03 * (float(np.ptp(Im_r)) or 1.0))
    lm_r = pk_r
    if len(lm_r) == 0:
        lm_r = argrelextrema(Im_r, np.less, order=order)[0]
    if len(lm_r) == 0:
        lm_r = argrelextrema(Im_r, np.less, order=max(3, order // 2))[0]

    if len(lm_r) > 0:
        deep_lm = lm_r[Im_r[lm_r] <= threshold]
        if len(deep_lm) > 0:
            idx_c = r0 + deep_lm[0]
        else:
            r0c = rev + max(int(ret_n * (_PEAK_START + 0.10)), 2)
            r1c = rev + min(int(ret_n * _PEAK_END), ret_n - 2)
            idx_c = r0c + int(np.argmin(Im[r0c:r1c]))
    else:
        r0c = rev + max(int(ret_n * 0.20), 2)
        r1c = rev + min(int(ret_n * 0.80), ret_n - 2)
        idx_c = r0c + int(np.argmin(Im[r0c:r1c]))

    Epa = float(df.loc[idx_a, "Vf"])
    Epc = float(df.loc[idx_c, "Vf"])
    return Epa, Epc, idx_a, idx_c


def _vf_plot(df: pd.DataFrame, offset: float) -> np.ndarray:
    """Potential axis in DISPLAY scale: raw Vf shifted by the reference offset."""
    return df["Vf"].values if offset == 0.0 else df["Vf"].values + offset


# ══════════════════════════════════════════════════════════════════════════
# STEP 6 — VOLTAMMETRY PLOTS
# ══════════════════════════════════════════════════════════════════════════

def plot_individual_cvs(
    records: list, cycle: int, reference: str,
    out_dir: str, offset: float = 0.0,
    conv=None, ylabel: str = None, suffix: str = "",
) -> None:
    """Step 6.1. Saves one PNG (and optional SVG) per CV.

    Runs unattended: no window is opened. One file is written per record,
    named cv_<file>_cycle<N><suffix>.png.

    Args:
        conv:   current conversion function (Im in A → plot units).
                Default: A → µA.
        ylabel: Y-axis label (may contain LaTeX). Default: "i (µA)".
        suffix: file-name suffix, e.g. "_dens" for current density.
    """
    if conv is None:
        conv = lambda i: i * 1e6
    if ylabel is None:
        ylabel = r"$i$ (µA)"
    for rec in records:
        df = rec["curves"].get(cycle)
        if df is None:
            continue
        clean_name = re.sub(r"[^\w\-.]", "_", rec["name"])
        V = _vf_plot(df, offset)

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(V, conv(df["Im"].values), color="#0072B2", lw=1.5)
        ax.axhline(0, color="gray", lw=0.7, ls="--")
        ax.set_xlabel(_t("xlabel_potential", ref=reference))
        ax.set_ylabel(ylabel)
        ax.set_title(_t("cv_title", name=rec["name"],
                        nu=_fmt_plain(rec["nu"] * 1000), c=cycle))
        plt.tight_layout()
        _save_fig(fig, out_dir, f"cv_{clean_name}_cycle{cycle}{suffix}.png")
        plt.close(fig)


def plot_combined_cvs(
    records: list, cycle: int, reference: str,
    out_dir: str, offset: float = 0.0,
    conv=None, ylabel: str = None, suffix: str = "",
) -> None:
    """Step 6.2. Overlays every CV in one figure, colored by scan rate.

    Uses a viridis gradient (slow → fast). The figure is saved and then
    shown on screen (blocking) so the user can inspect the curves before
    the analysis continues. Args are the same as plot_individual_cvs.
    """
    if conv is None:
        conv = lambda i: i * 1e6
    if ylabel is None:
        ylabel = r"$i$ (µA)"
    fig, ax = plt.subplots(figsize=(14, 8))
    colors = cm.viridis(np.linspace(0, 0.92, len(records)))

    for rec, color in zip(records, colors):
        df = rec["curves"].get(cycle)
        if df is None:
            continue
        V = _vf_plot(df, offset)
        ax.plot(V, conv(df["Im"].values),
                color=color, lw=1.3, label=_fmt_scan_rate(rec["nu"]))

    ax.axhline(0, color="gray", lw=0.7, ls="--")
    ax.set_xlabel(_t("xlabel_potential", ref=reference))
    ax.set_ylabel(ylabel)
    ax.set_title(_t("combined_title", c=cycle))
    ax.legend(fontsize=7, ncol=2, loc="best")
    fname = f"cv_combined{suffix}.png"
    _save_fig(fig, out_dir, fname)
    print()
    print(_t("combined_saved", fname=fname))
    print()
    print(_t("combined_review"))
    _maximize_window(fig)
    _info_box(fig, _t("combined_infobox"))
    fig.subplots_adjust(top=0.88, bottom=0.08, left=0.07, right=0.98)
    plt.show(block=True)


def plot_voltammograms(
    records: list, cycle: int, reference: str,
    out_dir: str, offset: float = 0.0, A: float = None,
) -> None:
    """Step 6. Asks the user for the current mode and generates the CV plots."""
    _step(6, _t("sec_plots"))
    print()
    print(_t("plot_mode_title"))
    print()
    print(_t("plot_mode1"))
    print(_t("plot_mode2"))
    print(_t("plot_mode3"))
    print()
    while True:
        mode = input(_t("choose_123")).strip() or "1"
        if mode in ("1", "2", "3"):
            break
        print()
        print(_t("err_invalid_option"))
        print()
    if mode in ("2", "3") and (A is None or A <= 0):
        _warn("no_area_warn")
        mode = "1"
    modes = []
    # Each mode stores: (key, conversion function, LaTeX label, console label, suffix)
    if mode in ("1", "3"):
        modes.append(("abs",  lambda i: i * 1e6,     r"$i$ (µA)",           _t("label_abs"),  ""))
    if mode in ("2", "3"):
        modes.append(("dens", lambda i: i * 1e6 / A, r"$j$ (µA cm$^{-2}$)", _t("label_dens"), "_dens"))
    for _, conv, ylabel, console_label, suffix in modes:
        print()
        print(_t("saving_individual", lab=console_label))
        plot_individual_cvs(records, cycle, reference, out_dir, offset,
                            conv=conv, ylabel=ylabel, suffix=suffix)
        print()
        print(_t("saved_n_cvs", n=len(records)))
        print()
        print(_t("combined_opening", lab=console_label))
        plot_combined_cvs(records, cycle, reference, out_dir, offset,
                          conv=conv, ylabel=ylabel, suffix=suffix)


# ══════════════════════════════════════════════════════════════════════════
# STEP 7 — INTERACTIVE BASELINE SELECTION
# ══════════════════════════════════════════════════════════════════════════

class _PointPickerWithUndo:
    """Interactive picker of 4 baseline points on a CV.

    Selection logic:
        P1, P2 → anodic baseline (snap restricted to the forward half-cycle)
        P3, P4 → cathodic baseline (snap restricted to the return half-cycle)

    The snap uses a 2D Euclidean distance normalized by the range of each
    axis, which makes the nearest point intuitive regardless of the relative
    scale between potential and current.

    Public attributes:
        pts      : list of (V, I_µA) of the selected points
        complete : True when the 4 points were marked and confirmed
    """

    def __init__(self, ax: plt.Axes,
                 Vf_curve: np.ndarray,
                 I_curve:  np.ndarray,
                 n: int = 4,
                 rev: int = None):
        self.ax       = ax
        self.Vf       = Vf_curve
        self.I        = I_curve
        self.n        = n
        self._rev     = rev if rev is not None else len(Vf_curve) // 2
        self.pts: list      = []
        self._artists: list = []
        self._finished      = False

        self._Vf_range = float(np.ptp(Vf_curve)) or 1.0
        self._Im_range = float(np.ptp(I_curve))  or 1.0

        self._cid = ax.figure.canvas.mpl_connect(
            "button_press_event", self._on_click
        )
        self._create_buttons()
        self._update_status()

    def _create_buttons(self) -> None:
        """Adds the ↩ Undo / ✔ Finish buttons and the status text box."""
        fig = self.ax.figure
        fig.subplots_adjust(top=0.91, bottom=0.16, left=0.07, right=0.98)

        ax_undo = fig.add_axes([0.60, 0.03, 0.17, 0.08])
        self._btn_undo = Button(ax_undo, _t("btn_undo"),
                                color="#FFCDD2", hovercolor="#EF9A9A")
        self._btn_undo.label.set_fontsize(11)
        self._btn_undo.on_clicked(self._on_undo)

        ax_done = fig.add_axes([0.79, 0.03, 0.17, 0.08])
        self._btn_done = Button(ax_done, _t("btn_finish"),
                                color="#A5D6A7", hovercolor="#66BB6A")
        self._btn_done.label.set_fontsize(11)
        self._btn_done.on_clicked(self._on_finish)

        self._txt_status = fig.text(
            0.5, 0.95, "",
            ha="center", va="top",
            fontsize=10.5,
            transform=fig.transFigure,
            bbox=dict(boxstyle="round,pad=0.4", fc="#F5F5F5",
                      ec="#BDBDBD", alpha=0.95),
            multialignment="center",
        )

    def _remove_last_point(self) -> None:
        """Pops the last point and its two artists (marker + annotation)."""
        if not self.pts:
            return
        self.pts.pop()
        for _ in range(min(2, len(self._artists))):
            self._artists.pop().remove()

    def _on_undo(self, _) -> None:
        """↩ Undo button: removes the last point and refreshes the status."""
        self._remove_last_point()
        self._update_status()
        self.ax.figure.canvas.draw_idle()

    def _on_finish(self, _) -> None:
        """✔ Finish button: closes the window only if all points are set."""
        if len(self.pts) < self.n:
            self._txt_status.set_text(
                _t("picker_missing", k=self.n - len(self.pts))
            )
            self._txt_status.set_color("#C62828")
            self.ax.figure.canvas.draw_idle()
            return
        self._finished = True
        plt.close(self.ax.figure)

    def _snap(self, x_click: float, y_click: float) -> tuple:
        """Snaps a click to the nearest curve point of the ACTIVE branch.

        Points 1–2 snap to the forward (anodic) half, points 3–4 to the
        return (cathodic) half. Distance is Euclidean in axis-normalized
        coordinates so the result is intuitive regardless of unit scales.
        """
        num = len(self.pts) + 1
        if num <= 2:
            Vf_b = self.Vf[:self._rev + 1]
            I_b  = self.I[:self._rev + 1]
        else:
            Vf_b = self.Vf[self._rev:]
            I_b  = self.I[self._rev:]
        dV  = (Vf_b - x_click) / self._Vf_range
        dI  = (I_b  - y_click) / self._Im_range
        idx = int(np.argmin(dV**2 + dI**2))
        return float(Vf_b[idx]), float(I_b[idx])

    def _add_point(self, V_snap: float, I_snap: float) -> None:
        """Stores the point and draws its marker + "P<n> (branch)" label."""
        self.pts.append((V_snap, I_snap))
        num   = len(self.pts)
        color = _COL_A if num <= 2 else _COL_C
        line, = self.ax.plot(V_snap, I_snap, "o",
                             color=color, ms=10, zorder=7,
                             markeredgecolor="white", markeredgewidth=1.5)
        branch = _t("ano_abbrev") if num <= 2 else _t("cat_abbrev")
        annot = self.ax.annotate(
            f"P{num} ({branch})", xy=(V_snap, I_snap),
            xytext=(9, 6), textcoords="offset points",
            fontsize=8, color=color, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", fc="white",
                      alpha=0.85, ec=color, lw=1.2),
        )
        self._artists.extend([line, annot])

    def _on_click(self, event) -> None:
        """Mouse handler: snaps the click and adds the point (max 4)."""
        if event.inaxes is not self.ax:
            return
        if len(self.pts) >= self.n or self._finished:
            return
        V_snap, I_snap = self._snap(event.xdata, event.ydata)
        self._add_point(V_snap, I_snap)
        self._update_status()
        self.ax.figure.canvas.draw_idle()

    def _update_status(self) -> None:
        """Refreshes the instruction box according to how many points exist."""
        n = len(self.pts)

        if n == 0:
            instruction = _t("picker_instr0")
            color = "#212121"
        elif n < 2:
            instruction = _t("picker_instr1", n=n + 1)
            color = _COL_A
        elif n == 2:
            instruction = _t("picker_instr2")
            color = _COL_C
        elif n == 3:
            instruction = _t("picker_instr3")
            color = _COL_C
        else:
            instruction = _t("picker_instr4")
            color = "#1B5E20"

        self._txt_status.set_text(instruction)
        self._txt_status.set_color(color)

    @property
    def complete(self) -> bool:
        """True once the 4 points were selected AND ✔ Finish was pressed."""
        return len(self.pts) >= self.n and self._finished

    def disconnect(self) -> None:
        """Detaches the click handler (call after the window is closed)."""
        self.ax.figure.canvas.mpl_disconnect(self._cid)


def baseline_correction(
    df: pd.DataFrame,
    name: str,
    reference: str,
    out_dir: str,
    offset: float = 0.0,
    reuse_pts_V: list = None,
) -> tuple:
    """Step 7. Baseline selection and peak-current correction for one CV.

    Flow:
      1. The CV is shown with both branches colored (unless reusing points);
         the auto-detected peaks appear as faint ▲▼ markers so the user can
         place P1–P4 clearly away from them.
      2. The user selects P1–P2 (anodic) and P3–P4 (cathodic) with
         snap-to-curve; each pair defines a linear baseline.
      3. The baseline-corrected peak currents are computed:
         ip = I(Ep) − baseline(Ep).
      4. A review window offers three options:
           a) ↩ Re-select baseline  → raises _RepeatSelection (caller restarts)
           b) ✎ Adjust peaks        → opens _manual_peak_fix, then re-reviews
           c) ✔ Continue            → accepts and returns

    Args:
        reuse_pts_V: optional list of the 4 baseline potentials (display
            scale) accepted on a previous file. When given, the manual
            picker is skipped: P1–P4 are snapped onto THIS curve at those
            potentials and the flow jumps straight to the review window,
            where everything can still be redone or adjusted.

    Returns:
        (ipa_A, ipc_A, Epa_V, Epc_V, pts_V) where pts_V is the list of the
        4 accepted baseline potentials, reusable for the next file.
    """
    V    = _vf_plot(df, offset)
    I_uA = df["Im"].values * 1e6

    plt.close("all")
    rev = _find_reversal(df["Vf"].values)
    rev = max(1, min(rev, len(df) - 2))

    if reuse_pts_V is not None and len(reuse_pts_V) == 4:
        # Snap each stored potential to the corresponding branch of this CV.
        pts = []
        for j, v_ref in enumerate(reuse_pts_V):
            seg = slice(0, rev + 1) if j < 2 else slice(rev, len(V))
            k = seg.start + int(np.argmin(np.abs(V[seg] - v_ref)))
            pts.append((float(V[k]), float(I_uA[k])))
        print()
        print(_t("reuse_note"))
    else:
        fig, ax = plt.subplots(figsize=(14, 8))

        ax.plot(V[:rev+1],  I_uA[:rev+1],  color=_COL_A_LINE, lw=1.8, zorder=3,
                label=_t("branch_anodic"))
        ax.plot(V[rev:],    I_uA[rev:],    color=_COL_C_LINE, lw=1.8, zorder=3,
                label=_t("branch_cathodic"))
        ax.axhline(0, color="gray", lw=0.7, ls="--", zorder=1)

        # Tentative auto-detected peaks (faint ▲▼): a visual anchor so the
        # user places P1–P4 clearly away from the faradaic peaks.
        try:
            _, _, idx_a_h, idx_c_h = detect_peaks(df)
            ax.plot(V[idx_a_h], I_uA[idx_a_h], "^", color=_COL_A, ms=13,
                    alpha=0.35, zorder=2, label=_t("peak_hint_lbl"))
            ax.plot(V[idx_c_h], I_uA[idx_c_h], "v", color=_COL_C, ms=13,
                    alpha=0.35, zorder=2)
        except Exception:
            pass

        ax.legend(fontsize=8, loc="upper right")
        ax.set_xlabel(_t("xlabel_potential", ref=reference), fontsize=10)
        ax.set_ylabel(r"$i$ (µA)", fontsize=10)
        ax.set_title(name, fontsize=10, fontweight="bold", pad=8)

        _maximize_window(fig)
        cap = _PointPickerWithUndo(ax, Vf_curve=V, I_curve=I_uA, n=4, rev=rev)

        print()
        print(_t("selecting", name=name))
        plt.show(block=True)

        if not cap.complete:
            raise RuntimeError(_t("sel_incomplete", name=name, n=len(cap.pts)))
        cap.disconnect()
        print(_t("sel_done", name=name))

        pts = cap.pts

    m_a, b_a = np.polyfit([pts[0][0], pts[1][0]], [pts[0][1], pts[1][1]], 1)
    m_c, b_c = np.polyfit([pts[2][0], pts[3][0]], [pts[2][1], pts[3][1]], 1)

    Epa_orig, Epc_orig, idx_a, idx_c = detect_peaks(df)
    Epa = Epa_orig + offset
    Epc = Epc_orig + offset

    # ── Review window with the option of adjusting the peaks manually ──────
    while True:
        Ic_uA = float(df.loc[idx_c, "Im"]) * 1e6
        Ia_uA = float(df.loc[idx_a, "Im"]) * 1e6

        ipc_uA = Ic_uA - (m_c * Epc + b_c)
        ipa_uA = Ia_uA - (m_a * Epa + b_a)

        V_lin = np.linspace(V.min(), V.max(), 500)
        fig2, ax2 = plt.subplots(figsize=(14, 8))
        ax2.plot(V[:rev+1], I_uA[:rev+1], color=_COL_A_LINE, lw=1.5,
                 label=_t("branch_anodic_s"))
        ax2.plot(V[rev:],   I_uA[rev:],   color=_COL_C_LINE, lw=1.5,
                 label=_t("branch_cathodic_s"))
        ax2.plot(V_lin, m_a * V_lin + b_a, "--", color=_COL_A, lw=1.3,
                 label=_t("baseline_anodic_lbl"))
        ax2.plot(V_lin, m_c * V_lin + b_c, "--", color=_COL_C, lw=1.3,
                 label=_t("baseline_cathodic_lbl"))
        for i, (pv, pi) in enumerate(pts):
            col = _COL_A if i < 2 else _COL_C
            ax2.plot(pv, pi, "s", color=col, ms=9, zorder=6,
                     markeredgecolor="white", markeredgewidth=1.2)
        ax2.plot(Epa, Ia_uA, "^", color=_COL_A, ms=14, zorder=7,
                 label=f"ip,a = {ipa_uA:.4f} µA  (Ep,a = {Epa:.4f} V)")
        ax2.plot(Epc, Ic_uA, "v", color=_COL_C, ms=14, zorder=7,
                 label=f"ip,c = {ipc_uA:.4f} µA  (Ep,c = {Epc:.4f} V)")
        ax2.axhline(0, color="gray", lw=0.7, ls="--")
        ax2.set_xlabel(_t("xlabel_potential", ref=reference), fontsize=10)
        ax2.set_ylabel(r"$i$ (µA)", fontsize=10)
        ax2.set_title(_t("baseline_fig_title", name=name), fontsize=10)
        ax2.legend(fontsize=8)

        clean_name = re.sub(r"[^\w\-.]", "_", name)
        _save_fig(fig2, out_dir, f"baseline_{clean_name}.png")

        fig2.subplots_adjust(top=0.88, bottom=0.18, left=0.07, right=0.98)
        _decision = {"action": None}

        # Three buttons: Re-select | Adjust peaks | Continue
        ax_rep  = fig2.add_axes([0.37, 0.04, 0.18, 0.09])
        ax_peak = fig2.add_axes([0.57, 0.04, 0.18, 0.09])
        ax_ok   = fig2.add_axes([0.77, 0.04, 0.18, 0.09])

        btn_rep  = Button(ax_rep,  _t("btn_redo_baseline"),
                          color="#FFCDD2", hovercolor="#E57373")
        btn_peak = Button(ax_peak, _t("btn_fix_peaks"),
                          color="#FFF9C4", hovercolor="#F9A825")
        btn_ok   = Button(ax_ok,   _t("btn_continue"),
                          color="#C8E6C9", hovercolor="#66BB6A")
        for b in (btn_rep, btn_peak, btn_ok):
            b.label.set_fontsize(10)

        _info_box(fig2, _t("review_infobox"), fc="#FFF9C4", ec="#F9A825")

        def _on_rep(_):
            _decision["action"] = "repeat"
            plt.close(fig2)

        def _on_peak(_):
            _decision["action"] = "peaks"
            plt.close(fig2)

        def _on_ok(_):
            _decision["action"] = "ok"
            plt.close(fig2)

        btn_rep.on_clicked(_on_rep)
        btn_peak.on_clicked(_on_peak)
        btn_ok.on_clicked(_on_ok)

        _maximize_window(fig2)
        plt.show(block=True)

        action = _decision["action"]

        if action == "repeat":
            raise _RepeatSelection

        if action == "peaks":
            # ── Manual peak adjustment ─────────────────────────────────────
            idx_a, idx_c = _manual_peak_fix(
                df, V, I_uA, rev, Epa, Epc, reference, offset
            )
            Epa = float(df.loc[idx_a, "Vf"]) + offset
            Epc = float(df.loc[idx_c, "Vf"]) + offset
            continue   # show the review window again with the new peaks

        break   # action == "ok"

    return ipa_uA * 1e-6, ipc_uA * 1e-6, Epa, Epc, [p[0] for p in pts]


def _manual_peak_fix(
    df: pd.DataFrame,
    V: np.ndarray,
    I_uA: np.ndarray,
    rev: int,
    Epa_auto: float,
    Epc_auto: float,
    reference: str,
    offset: float,
) -> tuple:
    """Interactive window to move the peak markers by hand.

    Clicking near the anodic (orange) branch moves ▲ (anodic maximum) to
    the snapped point; clicking near the cathodic (blue) branch moves ▼
    (cathodic minimum). The clicked branch is decided by which snap lands
    closer in normalized 2D distance. ↩ Undo reverts moves one at a time;
    ✔ Confirm closes the window.

    Args:
        V, I_uA:  curve in display scale (V already offset, I in µA).
        rev:      index of the sweep-reversal vertex.
        Epa_auto, Epc_auto: starting positions (display scale), usually
            from detect_peaks.

    Returns:
        (idx_a, idx_c) — row indices of the chosen peaks in df.
    """
    Vf_arr = df["Vf"].values
    Im_arr = df["Im"].values
    Vf_range = float(np.ptp(V)) or 1.0
    Im_range = float(np.ptp(I_uA)) or 1.0

    # Automatic starting indices
    idx_a = int(np.argmin(np.abs(Vf_arr - (Epa_auto - offset))))
    idx_c = int(np.argmin(np.abs(Vf_arr - (Epc_auto - offset))))

    fig, ax = plt.subplots(figsize=(14, 8))
    ax.plot(V[:rev+1], I_uA[:rev+1], color=_COL_A_LINE, lw=1.8, zorder=3,
            label=_t("branch_anodic_s"))
    ax.plot(V[rev:],   I_uA[rev:],   color=_COL_C_LINE, lw=1.8, zorder=3,
            label=_t("branch_cathodic_s"))
    ax.axhline(0, color="gray", lw=0.7, ls="--", zorder=1)

    # Active markers (updated with every click)
    mrkA, = ax.plot(V[idx_a], I_uA[idx_a], "^", color=_COL_A, ms=14, zorder=8,
                    markeredgecolor="white", markeredgewidth=1.5,
                    label=f"Ep,a = {V[idx_a]:.4f} V")
    mrkC, = ax.plot(V[idx_c], I_uA[idx_c], "v", color=_COL_C, ms=14, zorder=8,
                    markeredgecolor="white", markeredgewidth=1.5,
                    label=f"Ep,c = {V[idx_c]:.4f} V")
    ax.legend(fontsize=8, loc="upper right")
    ax.set_xlabel(_t("xlabel_potential", ref=reference), fontsize=10)
    ax.set_ylabel(r"$i$ (µA)", fontsize=10)
    ax.set_title(_t("peak_fig_title"), fontsize=10, fontweight="bold")

    fig.text(0.5, 0.95, _t("peak_infobox"),
             ha="center", va="top", fontsize=10.5,
             transform=fig.transFigure,
             bbox=dict(boxstyle="round,pad=0.4", fc="#F5F5F5",
                       ec="#BDBDBD", alpha=0.95),
             multialignment="center")

    fig.subplots_adjust(top=0.91, bottom=0.16, left=0.07, right=0.98)
    ax_undo = fig.add_axes([0.58, 0.03, 0.18, 0.08])
    btn_undo = Button(ax_undo, _t("btn_undo"),
                      color="#FFCDD2", hovercolor="#EF9A9A")
    btn_undo.label.set_fontsize(10)
    ax_confirm = fig.add_axes([0.78, 0.03, 0.18, 0.08])
    btn_confirm = Button(ax_confirm, _t("btn_confirm"),
                         color="#A5D6A7", hovercolor="#66BB6A")
    btn_confirm.label.set_fontsize(10)

    state = {"done": False}
    history = []   # (branch, previous_index) — enables ↩ Undo

    def _snap_branch(xc, yc, branch_slice):
        Vf_b = Vf_arr[branch_slice]
        Im_b = Im_arr[branch_slice] * 1e6
        dV   = (Vf_b - (xc - offset)) / Vf_range
        dI   = (Im_b - yc) / Im_range
        return branch_slice.start + int(np.argmin(dV**2 + dI**2))

    def _update_legend():
        mrkA.set_label(f"Ep,a = {V[idx_a]:.4f} V")
        mrkC.set_label(f"Ep,c = {V[idx_c]:.4f} V")
        ax.legend(fontsize=8, loc="upper right")

    def _on_click(ev):
        nonlocal idx_a, idx_c
        if ev.inaxes is not ax or state["done"]:
            return
        xc, yc = ev.xdata, ev.ydata
        # Determine which branch was clicked: forward (idx ≤ rev) or return (idx > rev).
        # Snap to each branch and pick the one with the smaller 2D distance.
        fwd_slice = slice(0, rev + 1)
        ret_slice = slice(rev, len(Vf_arr))
        i_fwd = _snap_branch(xc, yc, fwd_slice)
        i_ret = _snap_branch(xc, yc, ret_slice)
        dV_fwd = (Vf_arr[i_fwd] - (xc - offset)) / Vf_range
        dI_fwd = (Im_arr[i_fwd] * 1e6 - yc) / Im_range
        dV_ret = (Vf_arr[i_ret] - (xc - offset)) / Vf_range
        dI_ret = (Im_arr[i_ret] * 1e6 - yc) / Im_range
        dist_fwd = dV_fwd**2 + dI_fwd**2
        dist_ret = dV_ret**2 + dI_ret**2

        if dist_fwd <= dist_ret:
            # Click on the anodic branch → moves the maximum
            history.append(("a", idx_a))
            idx_a = i_fwd
            mrkA.set_xdata([V[idx_a]])
            mrkA.set_ydata([I_uA[idx_a]])
        else:
            # Click on the cathodic branch → moves the minimum
            history.append(("c", idx_c))
            idx_c = i_ret
            mrkC.set_xdata([V[idx_c]])
            mrkC.set_ydata([I_uA[idx_c]])

        _update_legend()
        fig.canvas.draw_idle()

    def _on_undo(_):
        nonlocal idx_a, idx_c
        if not history or state["done"]:
            return
        branch, prev = history.pop()
        if branch == "a":
            idx_a = prev
            mrkA.set_xdata([V[idx_a]])
            mrkA.set_ydata([I_uA[idx_a]])
        else:
            idx_c = prev
            mrkC.set_xdata([V[idx_c]])
            mrkC.set_ydata([I_uA[idx_c]])
        _update_legend()
        fig.canvas.draw_idle()

    def _on_confirm(_):
        state["done"] = True
        plt.close(fig)

    cid = fig.canvas.mpl_connect("button_press_event", _on_click)
    btn_undo.on_clicked(_on_undo)
    btn_confirm.on_clicked(_on_confirm)

    _maximize_window(fig)
    plt.show(block=True)
    fig.canvas.mpl_disconnect(cid)

    return idx_a, idx_c


def process_baselines(
    records: list, cycle: int, reference: str,
    out_dir: str, offset: float = 0.0,
) -> dict:
    """Step 7. Runs baseline_correction over every record.

    After the first completed file (and only if more remain) it asks once
    whether to reuse those P1–P4 potentials for the rest; in reuse mode
    each file opens directly in the review window. _RepeatSelection is
    caught so the user can redo a selection (or leave reuse for one file)
    without breaking the loop. Files may be skipped on repeated failure;
    at least 2 completed files are required to continue.

    Returns:
        dict of aligned arrays: nu (V/s), nu_sqrt, ipa (A), ipc (A),
        Epa (V), Epc (V) — one entry per completed file, sorted by ν.
    """
    _step(7, _t("sec_baseline"))
    print()
    print(_t("baseline_intro"))
    print(_t("baseline_ascii"))

    nu_l, ipa_l, ipc_l, Epa_l, Epc_l = [], [], [], [], []

    reuse_mode  = False   # asked once, after the first completed file
    reuse_asked = False
    last_pts_V  = None    # P1–P4 potentials of the last accepted baseline

    total = len(records)
    for n_rec, rec in enumerate(records, 1):
        print()
        print(f"  [{n_rec}/{total}]  {rec['name']}")
        df = rec["curves"].get(cycle)
        if df is None:
            _warn("cycle_missing", c=cycle, name=rec["name"])
            _note_skipped(rec["name"], _t("skip_reason_nocycle_n", c=cycle))
            continue

        use_reuse = reuse_mode and last_pts_V is not None
        success = False
        while not success:
            try:
                ipa, ipc, Epa, Epc, pts_V = baseline_correction(
                    df, rec["name"], reference, out_dir, offset,
                    reuse_pts_V=last_pts_V if use_reuse else None,
                )
                success = True
            except _RepeatSelection:
                if use_reuse:
                    # The user rejected the reused points → pick manually
                    # for this file (the new points become the template).
                    use_reuse = False
                print(_t("repeating", name=rec["name"]))
                continue
            except RuntimeError as exc:
                print(f"  ⚠️  {exc}")
                rep = input(_t("repeat_q")).strip().lower()
                if rep not in ("s", "y", "si", "sí", "yes"):
                    _warn("skipping", name=rec["name"])
                    _note_skipped(rec["name"], _t("skip_reason_baseline"))
                    break

        if not success:
            continue

        last_pts_V = pts_V
        if not reuse_asked and n_rec < total:
            reuse_asked = True
            print()
            reuse_mode = _ask_yes_no_q("reuse_baseline_q")

        nu_l.append(rec["nu"])
        ipa_l.append(ipa)
        ipc_l.append(ipc)
        Epa_l.append(Epa)
        Epc_l.append(Epc)

    if len(nu_l) < 2:
        raise RuntimeError(_t("need2_err"))

    nu = np.array(nu_l)
    return {
        "nu":      nu,
        "nu_sqrt": np.sqrt(nu),
        "ipa":     np.array(ipa_l),
        "ipc":     np.array(ipc_l),
        "Epa":     np.array(Epa_l),
        "Epc":     np.array(Epc_l),
    }


# ══════════════════════════════════════════════════════════════════════════
# STEP 9 — RANDLES–ŠEVČÍK ANALYSIS
# ══════════════════════════════════════════════════════════════════════════

def _K_randles(n: int, A: float, C: float, T: float) -> float:
    """Randles–Ševčík proportionality constant for a reversible system.

        ip = K · √ν    →    K = 0.4463 · n · F · A · C · √(nF/RT)

    0.4463 is the numerical factor for semi-infinite planar diffusion.
    Units of K: A / (V/s)^(1/2)   [with A in cm², C in mol/cm³, T in K]
    """
    return 0.4463 * n * F * A * C * np.sqrt(n * F / (R * T))


def _choose_indices(nu_arr: np.ndarray, desc: str,
                    delta_Ep_arr: np.ndarray = None,
                    auto_mode: str = "le",
                    flag_mask: np.ndarray = None,
                    flag_note: str = None) -> np.ndarray:
    """Shows the list of scan rates and asks for the indices to fit.

    Accepted formats (ranges/indices combinable with commas):
        ENTER       → all the points
        0-4         → continuous range from index 0 to 4 inclusive
        0-3,5-7     → multiple ranges (skip an outlier, for example)
        0,2,4       → individual indices
        auto X      → every point with ΔEp ≤ X mV (auto_mode="le", Randles)
                      or with ΔEp ≥ X mV (auto_mode="ge", Nicholson)

    `flag_mask` marks rows with a ⚠ icon and `flag_note` explains its
    meaning below the list (used to flag scan rates outside the Nicholson
    domain without removing them from the selectable list).

    The selection can be repeated as many times as desired.
    """
    cmp_sym = "≤" if auto_mode == "le" else "≥"
    while True:
        print(_t("speeds_avail", desc=desc))
        print()
        max_mV = max(len(_fmt_plain(nu * 1000)) for nu in nu_arr)
        max_Vs = max(len(_fmt_plain(nu)) for nu in nu_arr)
        for i, nu in enumerate(nu_arr):
            dEp_str = ""
            if delta_Ep_arr is not None and i < len(delta_Ep_arr):
                dEp_str = f"   ΔEp = {delta_Ep_arr[i]*1000:.1f} mV"
            flag = ""
            if flag_mask is not None and i < len(flag_mask) and flag_mask[i]:
                flag = "   ⚠"
            nu_mV = _fmt_scan_rate(nu)
            nu_Vs = f"({_fmt_plain(nu)} V/s)"
            print(f"    [{i}]  {nu_mV:<{max_mV+5}} {nu_Vs:<{max_Vs+3}}{dEp_str}{flag}")
        print()
        if flag_note and flag_mask is not None and np.any(flag_mask):
            print(flag_note)
            print()
        print(_t("formats_hint"))
        if delta_Ep_arr is not None:
            print(_t("auto_hint_le" if auto_mode == "le" else "auto_hint_ge"))
        entry = input("  > ").strip()
        if entry == "":
            return np.arange(len(nu_arr))
        m_auto = re.fullmatch(r"auto\s+(\d+(?:\.\d+)?)", entry.lower())
        if m_auto and delta_Ep_arr is not None:
            thr    = float(m_auto.group(1))
            dEp_mV = np.asarray(delta_Ep_arr)[:len(nu_arr)] * 1000.0
            mask   = dEp_mV <= thr if auto_mode == "le" else dEp_mV >= thr
            idx    = np.where(mask)[0]
            if idx.size == 0:
                print()
                print(_t("err_auto_none", cmp=cmp_sym, thr=thr))
                print()
                continue
            print(_t("using_n", n=len(idx), lst=[int(i) for i in idx]))
            return idx
        indices = set()
        valid   = True
        for part in entry.split(","):
            part = part.strip()
            m = re.fullmatch(r"(\d+)-(\d+)", part)
            if m:
                a, b = int(m.group(1)), int(m.group(2))
                if 0 <= a <= b < len(nu_arr):
                    indices.update(range(a, b + 1))
                else:
                    valid = False
                    break
            elif re.fullmatch(r"\d+", part):
                k = int(part)
                if 0 <= k < len(nu_arr):
                    indices.add(k)
                else:
                    valid = False
                    break
            else:
                valid = False
                break
        if valid and indices:
            idx = np.array(sorted(indices))
            print(_t("using_n", n=len(idx), lst=[int(i) for i in idx]))
            return idx
        print()
        print(_t("err_idx_format"))
        print()


def compute_randles_sevcik(
    data: dict, params: dict, out_dir: str
) -> tuple:
    """Step 9.2. Randles–Ševčík analysis: linear fit of ip vs √ν.

    The user picks which scan rates enter the fit (the reversible region,
    where ΔEp is low and ~constant; the listed ΔEp values help choose).
    The fit can be repeated from a button on the plot until the user is
    satisfied. Slopes give the diffusion coefficients: D = (slope/K)².

    Uncertainties are propagated from the standard error of each slope:
    σ_D = 2·D·(σ_m/|m|).

    Returns:
        (Do, Dr, dDo, dDr) in cm²/s — oxidized/reduced species and their
        1-σ uncertainties.
    """
    _sep(_t("sec_randles"))
    _print_params_summary(params)
    nu    = data["nu"]
    nu_sq = data["nu_sqrt"]
    ipa   = data["ipa"]
    ipc   = data["ipc"]
    n, A, C, T = params["n"], params["A"], params["C"], params["T"]
    K = _K_randles(n, A, C, T)

    while True:
        _clear_stage_warnings()   # a re-fit invalidates the previous warnings
        delta_Ep_data = np.abs(data["Epa"] - data["Epc"])
        idx  = _choose_indices(nu, _t("desc_randles"), delta_Ep_arr=delta_Ep_data)
        nu_s = nu_sq[idx]

        slope_a, int_a, r_a, _, se_a = linregress(nu_s, ipa[idx])
        slope_c, int_c, r_c, _, se_c = linregress(nu_s, np.abs(ipc[idx]))

        Do = (slope_a / K) ** 2
        Dr = (slope_c / K) ** 2

        if Do <= 0 or np.isnan(Do):
            if slope_a < 0:
                Do = (abs(slope_a) / K) ** 2
                _warn("neg_slope_a")
            else:
                raise RuntimeError(_t("do_fail"))
        if Dr <= 0 or np.isnan(Dr):
            if slope_c < 0:
                Dr = (abs(slope_c) / K) ** 2
                _warn("neg_slope_c")
            else:
                raise RuntimeError(_t("dr_fail"))

        # Uncertainty propagation:  D = (m/K)²  →  σ_D = 2·D·(σ_m/|m|)
        # σ_m is the standard error of the fitted slope (scipy.stats.linregress).
        dDo = 2.0 * Do * (se_a / abs(slope_a)) if slope_a != 0 else float("nan")
        dDr = 2.0 * Dr * (se_c / abs(slope_c)) if slope_c != 0 else float("nan")

        print()
        print(f"  Dₒ = {_fmt_sci(Do)} ± {_fmt_sci(dDo, 1)} cm²/s   (R² = {r_a**2:.4f})")
        print(f"  Dᵣ = {_fmt_sci(Dr)} ± {_fmt_sci(dDr, 1)} cm²/s   (R² = {r_c**2:.4f})")

        # Quality checks (warnings only; the user stays in control).
        if r_a ** 2 < _R2_MIN:
            _warn("warn_lowR2", branch=_t("warn_branch_a"),
                  r2=r_a ** 2, thr=_R2_MIN)
        if r_c ** 2 < _R2_MIN:
            _warn("warn_lowR2", branch=_t("warn_branch_c"),
                  r2=r_c ** 2, thr=_R2_MIN)
        if np.any(np.abs(data["Epa"][idx] - data["Epc"][idx]) > _IRREV_DEP_V):
            _warn("warn_irrev", lim=_IRREV_DEP_V * 1000)

        for D_val, lbl in [(Do, "Dₒ"), (Dr, "Dᵣ")]:
            if D_val > 1e-4 or D_val < 1e-8:
                _warn("d_out_of_range", lbl=lbl)

        mask_excl = np.ones(len(nu), dtype=bool)
        mask_excl[idx] = False
        x_fit = np.linspace(nu_s.min(), nu_s.max(), 300)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
        fig.suptitle(_t("rs_suptitle"), fontsize=13, fontweight="bold")

        D_labels = [r"$D_{\mathrm{O}}$", r"$D_{\mathrm{R}}$"]
        for ax, ip_sel, ip_excl, slope, inter, r, D, dD, title, color, lbl_D in [
            (ax1, ipa[idx],         ipa[mask_excl],
             slope_a, int_a, r_a, Do, dDo, r"$i_{p,a}$ (A) vs $\sqrt{\nu}$",  "#0072B2", D_labels[0]),
            (ax2, np.abs(ipc[idx]), np.abs(ipc[mask_excl]),
             slope_c, int_c, r_c, Dr, dDr, r"$|i_{p,c}|$ (A) vs $\sqrt{\nu}$", "#D55E00", D_labels[1]),
        ]:
            # ip is plotted in A (the SI units used in Randles–Ševčík).
            # The Y axis is formatted in scientific notation with ScalarFormatter.
            ax.scatter(nu_s, ip_sel, color=color, s=70, zorder=5,
                       label=_t("used_lbl"))
            if mask_excl.any():
                ax.scatter(nu_sq[mask_excl], ip_excl,
                           color="gray", s=50, alpha=0.5, zorder=4,
                           label=_t("unused_lbl"))
            ax.plot(
                x_fit, slope * x_fit + inter, "k--", lw=1.6,
                label=(f"y = {_fmt_sci(slope)}·x + {_fmt_sci(inter)}\n"
                       f"R² = {r**2:.6f}\n{lbl_D} = {_fmt_sci(D)} ± {_fmt_sci(dD, 1)} cm²/s")
            )
            _sci_fmt_ax(ax)
            ax.set_xlabel(r"$\sqrt{\nu}$ ((V s$^{-1}$)$^{1/2}$)")
            ax.set_ylabel(r"$i_p$ (A)")
            ax.set_title(title)
            ax.legend(fontsize=8)

        _save_fig(fig, out_dir, "randles_sevcik.png")
        fig.subplots_adjust(top=0.88, bottom=0.16, left=0.07, right=0.97, wspace=0.28)

        # "↩ Repeat selection" button — lets the user change the fitting range
        # without leaving the plot. Pressing it signals and closes the window;
        # the outer loop calls _choose_indices again.
        _decision_rs = {"repeat": False}

        ax_rep_rs = fig.add_axes([0.38, 0.03, 0.24, 0.08])
        ax_ok_rs  = fig.add_axes([0.64, 0.03, 0.20, 0.08])
        btn_rep_rs = Button(ax_rep_rs, _t("btn_repeat_sel"),
                            color="#FFCDD2", hovercolor="#E57373")
        btn_ok_rs  = Button(ax_ok_rs,  _t("btn_continue"),
                            color="#C8E6C9", hovercolor="#66BB6A")
        btn_rep_rs.label.set_fontsize(10)
        btn_ok_rs.label.set_fontsize(10)

        _info_box(fig,
                  r"Randles–Ševčík: $i_p$ (A) vs $\sqrt{\nu}$." + "\n" + _t("rs_infobox"))

        def _on_rep_rs(_):
            _decision_rs["repeat"] = True
            plt.close(fig)

        def _on_ok_rs(_):
            plt.close(fig)
        btn_rep_rs.on_clicked(_on_rep_rs)
        btn_ok_rs.on_clicked(_on_ok_rs)

        _maximize_window(fig)
        plt.show(block=True)
        plt.close(fig)
        print()
        print(_t("png_saved", fname="randles_sevcik.png"))

        if not _decision_rs["repeat"]:
            break
    return Do, Dr, dDo, dDr


# ══════════════════════════════════════════════════════════════════════════
# STEPS 8 AND 10 — PEAK SEPARATION, NICHOLSON Ψ AND k⁰
# ══════════════════════════════════════════════════════════════════════════

def compute_peak_separation(data: dict) -> np.ndarray:
    """Step 8. Computes and shows ΔEp = |Epa − Epc| for each scan rate.

    Returns an array of ΔEp in V.
    """
    _step(8, _t("sec_dEp"))
    print()
    delta_Ep = np.abs(data["Epa"] - data["Epc"])
    max_mV = max(len(_fmt_plain(nu * 1000)) for nu in data["nu"])
    max_Vs = max(len(_fmt_plain(nu)) for nu in data["nu"])
    for nu, dep in zip(data["nu"], delta_Ep):
        nu_mV = _fmt_scan_rate(nu)
        nu_Vs = f"({_fmt_plain(nu)} V/s)"
        print(f"  ν = {nu_mV:<{max_mV+5}} {nu_Vs:<{max_Vs+7}}  ΔEp = {dep*1000:.2f} mV")
    print()
    return delta_Ep


def compute_psi(delta_Ep: np.ndarray, n: int) -> np.ndarray:
    """Nicholson dimensionless parameter Ψ (used in step 10).

    Lavagnini & Magno equation (Electroanalysis 2004, 16(6), 505):
        Ψ = (−0.6288 + 0.0021·X) / (1 − 0.017·X)
        X = n · |ΔEp|  (in mV)

    Note on the coefficient: the correct value is 0.0021 (not 0.021 as it
    appears in some papers, which is a historical typo).

    Validity domain: X ∈ [60, 299] mV → quasi-reversible region
    (Nicholson core [60, 212] mV + Lavagnini extension up to ~299 mV).
    Outside the domain (Ψ ≤ 0 or denominator ≈ 0) NaN is returned.
    """
    X = n * np.abs(np.asarray(delta_Ep, dtype=float)) * 1000.0

    num = -0.6288 + 0.0021 * X
    den =  1.0    - 0.017  * X

    with np.errstate(divide="ignore", invalid="ignore"):
        psi = np.where(np.abs(den) > 1e-9, num / den, np.nan)

    # Explicit domain filter: Ψ is only valid in the quasi-reversible
    # region. Nicholson (1965) tabulates [60, 212] mV; Lavagnini & Magno
    # (2004) extend the working curve to ~299 mV (with lower accuracy
    # between 212 and 299 mV — compute_k0 flags those points with ⚠ in
    # the selection list). The lower bound also avoids the singularity at
    # X ≈ 58.82 mV, which would otherwise produce spurious Ψ values of up
    # to ~28 000 that pass the psi>0 filter.
    psi = np.where((X >= 60.0) & (X <= 299.0), psi, np.nan)
    psi = np.where(psi > 0, psi, np.nan)

    return psi


def compute_nicholson_x(
    nu: np.ndarray, n: int, D: float, T: float
) -> np.ndarray:
    """X axis of the Nicholson plot: (πnFDν/RT)^(−1/2).

    Units: s^(1/2) cm^(−1/2). D must be the average of Dₒ and Dᵣ in cm²/s.
    Plotted against Ψ, the slope of the resulting line is k⁰ (cm/s).
    """
    return 1.0 / np.sqrt(np.pi * n * F * D * nu / (R * T))


def compute_k0(
    data: dict,
    delta_Ep: np.ndarray,
    Do: float,
    Dr: float,
    params: dict,
    out_dir: str,
) -> tuple:
    """Step 10.2. Heterogeneous rate constant k⁰ via the Nicholson method.

    Linear fit of Ψ vs (πnFDν/RT)^(−1/2); the fitted slope IS k⁰, so its
    standard error is σ(k⁰). Every scan rate is listed and selectable;
    points outside the classical Nicholson domain are flagged with ⚠ (see
    compute_psi), and the ones whose Ψ is undefined are dropped from the
    fit with an explicit notice. 'auto X' selects ΔEp ≥ X mV here, since
    Nicholson favors high peak separations. As in Randles–Ševčík, the
    fitting range can be chosen and repeated interactively.

    Returns:
        (k0, dk0) in cm/s — value and 1-σ uncertainty.
    """
    _sep(_t("sec_k0"))
    _print_params_summary(params)
    n, T  = params["n"], params["T"]
    nu    = data["nu"]
    # D_avg is the average of Dₒ and Dᵣ. The Nicholson method assumes Do ≈ Dr;
    # if they differ a lot, k⁰ will have higher uncertainty (see Nicholson 1965).
    D_avg = (Do + Dr) / 2.0

    # Nicholson assumes Dₒ ≈ Dᵣ; warn (do not block) if they diverge a lot.
    if Dr > 0 and Do > 0:
        ratio = max(Do / Dr, Dr / Do)
        if ratio > _DODR_MAX:
            print()
            _warn("warn_do_dr", ratio=ratio)
            print()

    psi    = compute_psi(delta_Ep, n)
    x_nich = compute_nicholson_x(nu, n, D_avg, T)

    # Every scan rate stays selectable. The ⚠ flag marks the ones outside
    # the classical Nicholson domain (60–212 mV); those whose Ψ is
    # undefined (outside the Lavagnini range 60–299 mV) are dropped from
    # the fit — with a notice — if the user selects them.
    finite    = np.isfinite(psi) & np.isfinite(x_nich)
    X_mV      = n * np.abs(delta_Ep) * 1000.0
    flag_mask = (X_mV < 60.0) | (X_mV > 212.0)

    while True:
        idx = _choose_indices(nu, _t("desc_nicholson"), delta_Ep_arr=delta_Ep,
                              auto_mode="ge", flag_mask=flag_mask,
                              flag_note=_t("ni_flag_note"))
        sel_ok = idx[finite[idx]]
        n_drop = int(len(idx) - len(sel_ok))
        if n_drop > 0:
            print()
            lines = [_t("ni_dropped", n=n_drop)]
            for i in idx[~finite[idx]]:
                lines.append(f"       ν = {_fmt_plain(nu[i] * 1000)} mV/s"
                             f"   ΔEp = {delta_Ep[i] * 1000:.1f} mV")
            _warn_text("\n".join(lines))
        if len(sel_ok) < 2:
            print()
            print(_t("ni_need2"))
            print()
            continue
        psi_sel = psi[sel_ok]
        x_sel   = x_nich[sel_ok]

        slope, inter, r, _, se_k = linregress(x_sel, psi_sel)
        k0  = float(slope)
        dk0 = float(se_k)   # the slope IS k⁰, so its std. error is σ(k⁰)
        r2  = float(r ** 2)
        print()
        print(f"  k⁰ = {_fmt_sci(k0)} ± {_fmt_sci(dk0, 1)} cm/s  (R² = {r2:.4f})")

        mask_excl = finite.copy()
        mask_excl[sel_ok] = False   # Ψ defined but not used in the fit
        x_fit = np.linspace(x_sel.min(), x_sel.max(), 300)

        fig, ax = plt.subplots(figsize=(12, 8))
        if mask_excl.any():
            ax.scatter(x_nich[mask_excl], psi[mask_excl],
                       color="gray", s=55, alpha=0.55, zorder=4,
                       label=_t("unused_lbl"))
        ax.scatter(x_sel, psi_sel, color="#CC79A7", s=75, zorder=5,
                   label=_t("used_fit_lbl"))
        ax.plot(
            x_fit, slope * x_fit + inter, "k--", lw=1.8,
            label=_t("ni_fit_lbl", p=_fmt_sci(slope), b=_fmt_sci(inter),
                     r2=r2, k0=_fmt_sci(k0))
        )
        ax.set_xlabel(r"$(\pi n F D \nu / R T)^{-1/2}$ (s$^{1/2}$ cm$^{-1/2}$)")
        ax.set_ylabel(_t("ni_ylabel"))
        ax.set_title(_t("ni_title"))
        ax.legend(fontsize=8)
        _save_fig(fig, out_dir, "nicholson.png")
        fig.subplots_adjust(top=0.88, bottom=0.16, left=0.09, right=0.97)

        _decision_ni = {"repeat": False}

        ax_rep_ni = fig.add_axes([0.38, 0.03, 0.24, 0.08])
        ax_ok_ni  = fig.add_axes([0.64, 0.03, 0.20, 0.08])
        btn_rep_ni = Button(ax_rep_ni, _t("btn_repeat_sel"),
                            color="#FFCDD2", hovercolor="#E57373")
        btn_ok_ni  = Button(ax_ok_ni,  _t("btn_continue"),
                            color="#C8E6C9", hovercolor="#66BB6A")
        btn_rep_ni.label.set_fontsize(10)
        btn_ok_ni.label.set_fontsize(10)

        _info_box(fig,
                  r"Nicholson: $\Psi$ vs $(\pi nFD\nu/RT)^{-1/2}$." + "\n" + _t("ni_infobox"))

        def _on_rep_ni(_):
            _decision_ni["repeat"] = True
            plt.close(fig)

        def _on_ok_ni(_):
            plt.close(fig)
        btn_rep_ni.on_clicked(_on_rep_ni)
        btn_ok_ni.on_clicked(_on_ok_ni)

        _maximize_window(fig)
        plt.show(block=True)
        plt.close(fig)
        print()
        print(_t("png_saved", fname="nicholson.png"))

        if not _decision_ni["repeat"]:
            break
    return k0, dk0


def plot_delta_Ep(
    data: dict,
    delta_Ep: np.ndarray,
    out_dir: str,
    reason: str = "Randles",
) -> None:
    """Steps 9.1 / 10.1. Plots ΔEp vs ν (log x-axis) and blocks for review.

    Shown twice with different on-figure guidance (`reason`):
      "Randles"   → pick the reversible region (ΔEp low and ~constant)
      "Nicholson" → pick the quasi-reversible region (ΔEp grows with ν)
    The figure is saved once as delta_Ep_vs_nu.png.
    """
    nu     = data["nu"]
    dEp_mV = delta_Ep * 1000.0

    fig, ax = plt.subplots(figsize=(12, 7))
    ax.semilogx(nu, dEp_mV, "s-", color="#0072B2", ms=7, lw=1.5,
                label=r"$\Delta E_p$")
    ax.set_xlabel(r"$\nu$ (V s$^{-1}$)", fontsize=11)
    ax.set_ylabel(r"$\Delta E_p$ (mV)", fontsize=11)
    ax.set_title(_t("dEp_title"), fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, which="both", ls="--", alpha=0.4)
    _save_fig(fig, out_dir, "delta_Ep_vs_nu.png")
    print(_t("png_saved", fname="delta_Ep_vs_nu.png"))
    instr = _t("dEp_infobox_rs") if reason == "Randles" else _t("dEp_infobox_ni")
    _info_box(fig, instr)
    fig.subplots_adjust(top=0.88, bottom=0.10, left=0.09, right=0.97)
    _maximize_window(fig)
    plt.show(block=True)
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════
# STEP 11 — SAVING RESULTS
# ══════════════════════════════════════════════════════════════════════════

def _save_table(
    data: dict,
    delta_Ep: np.ndarray,
    Do: float,
    Dr: float,
    k0: float,
    params: dict,
    out_dir: str,
    fmt: str = "xlsx",
) -> None:
    """Step 11. Saves the per-scan-rate results table (.xlsx or .csv).

    One row per scan rate: ν, √ν, Epa, Epc, ipa, ipc, |ipa/ipc|, ΔEp,
    Ψ and the Nicholson x-axis value. Potentials are labeled with the
    display reference electrode.
    """
    _step(11, _t("sec_results"))
    print()
    n, T  = params["n"], params["T"]
    nu    = data["nu"]
    D_avg = (Do + Dr) / 2.0
    psi   = compute_psi(delta_Ep, n)
    x_n   = compute_nicholson_x(nu, n, D_avg, T)

    ref_label = params["ref_plot"]["label"]
    table = pd.DataFrame({
        _t("col_scanrate"):                       nu,
        "sqrt(nu) ((V/s)^(1/2))":                data["nu_sqrt"],
        f"E_pa (V vs. {ref_label})":              data["Epa"],
        f"E_pc (V vs. {ref_label})":              data["Epc"],
        _t("col_ipa"):                            data["ipa"],
        _t("col_ipc"):                            data["ipc"],
        "i_pa / i_pc":                            np.where(
            np.abs(data["ipc"]) > 1e-12,
            np.abs(data["ipa"] / data["ipc"]),
            np.nan,
        ),
        "dE_p (mV)":                              delta_Ep * 1000.0,
        "Psi (Nicholson)":                        psi,
        "(pi*n*F*D*nu/(R*T))^(-1/2) (s^1/2/cm^1/2)": x_n,
    })

    base = "resultados_voltametria" if LANG == "es" else "cv_results_table"
    if fmt == "xlsx":
        try:
            import openpyxl  # noqa
        except ImportError:
            raise ImportError(_t("openpyxl_err"))
        path = os.path.join(out_dir, f"{base}.xlsx")
        table.to_excel(path, index=False)
    else:
        path = os.path.join(out_dir, f"{base}.csv")
        table.to_csv(path, index=False, float_format="%.8e")
    print(_t("table_saved", path=path))
    print()


def _save_cvs(
    records: list,
    cycle: int,
    reference: str,
    out_dir: str,
    offset: float = 0.0,
    fmt: str = "xlsx",
) -> None:
    """Step 11. Saves the raw curves of the analyzed cycle, side by side.

    Two columns per scan rate — potential (display scale, V) and current
    (µA) — padded with NaN to the longest curve so everything fits in one
    sheet/CSV for re-plotting in other software.
    """
    dfs = {}
    for rec in records:
        df = rec["curves"].get(cycle)
        if df is None:
            continue
        nu_label = _fmt_scan_rate(rec["nu"])
        dfs[nu_label] = {
            _t("col_pot", ref=reference, nu=nu_label): df["Vf"].values + offset,
            _t("col_cur", nu=nu_label):                df["Im"].values * 1e6,
        }

    if not dfs:
        _warn("no_cv_data")
        return
    max_len = max(len(next(iter(d.values()))) for d in dfs.values())
    cols = {}
    for nu_label, d in dfs.items():
        for col_name, arr in d.items():
            padded = list(arr) + [float("nan")] * (max_len - len(arr))
            cols[col_name] = padded

    base = f"cvs_ciclo{cycle}" if LANG == "es" else f"cvs_cycle{cycle}"
    if fmt == "xlsx":
        try:
            import openpyxl  # noqa
        except ImportError:
            raise ImportError(_t("openpyxl_err"))
        path = os.path.join(out_dir, f"{base}.xlsx")
        pd.DataFrame(cols).to_excel(path, index=False)
    else:
        path = os.path.join(out_dir, f"{base}.csv")
        pd.DataFrame(cols).to_csv(path, index=False, float_format="%.8e")
    print(_t("cvs_saved", path=path))
    print()


def save_results(data, delta_Ep, Do, Dr, k0, params, out_dir, fmt="xlsx"):
    """Public wrapper of _save_table (kept as the stable entry point)."""
    _save_table(data, delta_Ep, Do, Dr, k0, params, out_dir, fmt)


def save_cvs(records, cycle, reference, out_dir, offset=0.0, fmt="xlsx"):
    """Public wrapper of _save_cvs (kept as the stable entry point)."""
    _save_cvs(records, cycle, reference, out_dir, offset, fmt)


def save_summary_txt(params: dict, Do: float, Dr: float, k0: float,
                     out_dir: str,
                     dDo: float = float("nan"), dDr: float = float("nan"),
                     dk0: float = float("nan")) -> None:
    """Step 11. Writes a plain-text summary (parameters + results ± σ).

    The file name is localized (resumen_resultados.txt / results_summary.txt).
    The uncertainty of D_avg is 0.5·√(σ_Dₒ² + σ_Dᵣ²).
    """
    base = "resumen_resultados" if LANG == "es" else "results_summary"
    path = os.path.join(out_dir, f"{base}.txt")
    ref_exp  = params["ref"]
    ref_plot = params["ref_plot"]
    lines = [
        _t("summary_header"),
        "=" * 52,
        "",
        _t("summary_params"),
        f"  n  =  {params['n']}",
        f"  A  =  {_fmt_sci(params['A'], 3)} cm²",
        f"  C  =  {_fmt_sci(params['C'], 3)} mol/cm³",
        f"  T  =  {params['T']:.2f} K",
    ]
    if params["offset_V"] != 0.0:
        lines += [
            "",
            _t("summary_refconv"),
            f"  {ref_exp['label']}  →  {ref_plot['label']}",
            f"  Offset  = {params['offset_V']:+.5f} V",
        ]
    dDavg = 0.5 * float(np.hypot(dDo, dDr))
    lines += [
        "",
        _t("summary_results"),
        _t("summary_do", v=_fmt_sci(Do, 3), dv=_fmt_sci(dDo, 1)),
        _t("summary_dr", v=_fmt_sci(Dr, 3), dv=_fmt_sci(dDr, 1)),
        _t("summary_davg", v=_fmt_sci((Do + Dr) / 2, 3), dv=_fmt_sci(dDavg, 1)),
        f"  k⁰     =  {_fmt_sci(k0, 3)} ± {_fmt_sci(dk0, 1)} cm/s",
        "",
        _t("summary_files", path=out_dir),
    ]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(_t("summary_saved", path=path))


def show_summary(params: dict, Do: float, Dr: float, k0: float,
                 dDo: float = float("nan"), dDr: float = float("nan"),
                 dk0: float = float("nan")) -> None:
    """Final console summary: parameters, reference conversion, D and k⁰ ± σ."""
    _sep(_t("sec_summary"))
    print()
    print(f"  n  =  {params['n']}")
    print(f"  A  =  {_fmt_sci(params['A'])} cm²")
    print(f"  C  =  {_fmt_sci(params['C'])} mol/cm³")
    print(f"  T  =  {params['T']:.2f} K")
    print()
    ref_plot = params["ref_plot"]
    if params["offset_V"] != 0.0:
        print(_t("console_refplots", lab=ref_plot["label"]))
        print(f"    E vs. SHE  = {ref_plot['E_vs_SHE']:+.5f} V")
        print(f"    Offset     = {params['offset_V']:+.5f} V")
    print(_t("console_do", v=_fmt_sci(Do), dv=_fmt_sci(dDo, 1)))
    print(_t("console_dr", v=_fmt_sci(Dr), dv=_fmt_sci(dDr, 1)))
    print(_t("console_davg", v=_fmt_sci((Do + Dr) / 2),
             dv=_fmt_sci(0.5 * float(np.hypot(dDo, dDr)), 1)))
    print(f"  k⁰     =  {_fmt_sci(k0)} ± {_fmt_sci(dk0, 1)} cm/s")


# ══════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════

def main():
    """Program entry point. Runs the full pipeline (steps 1–11):

    0.   Language (Español/English) and potentiostat (Gamry/Autolab) selection
    1.   Data file selection
    2.   Output folder and format
    3.   Experimental parameters (A, C, n, T, reference electrode)
    4.   File reading and scan rates (estimated + confirmed for Autolab)
    5.   Selection of the cycle to analyze
    6.   Voltammetry plots (individual + combined)
    7.   Interactive baseline selection and current correction
         (P1–P4 of the first file can be reused for the rest)
    8.   Peak separation ΔEp
    9.   Randles–Ševčík: 9.1 ΔEp vs ν review → 9.2 fit → Dₒ, Dᵣ (± σ)
    10.  Nicholson: 10.1 ΔEp vs ν review → 10.2 Ψ fit → k⁰ (± σ)
    11.  Saving the results (xlsx/csv table, PNGs/SVGs, .txt summary)

    Flow: the console is never cleared and no ENTER is requested between
    stages; the plot windows pause the flow naturally and a checkpoint
    only stops (with a recap) when warnings were recorded.
    Experimental parameters entered in step 3 are stored as
    cv_profile.json next to the data and offered for reuse on later runs.
    """
    select_language()

    W = 74
    top = "═" * W
    def _L(txt):
        pad = W - len(txt)
        return f"║{chr(32)*(pad//2)}{txt}{chr(32)*(pad - pad//2)}║"
    print()
    print(f"╔{top}╗")
    print(_L(_t("banner_title")))
    print(_L(_t("banner_methods")))
    print(_L(_t("banner_version")))
    print(f"╠{top}╣")
    print(_L(_t("banner_author")))
    print(_L(_t("banner_collab")))
    print(f"╚{top}╝")

    pstat = select_potentiostat()

    input_folder, files = select_files(pstat)

    _checkpoint()
    out_dir, out_fmt = select_output_folder(input_folder)

    # Check openpyxl before starting the processing.
    # If it is not installed and xlsx was chosen, better to fail now than
    # when saving.
    if out_fmt == "xlsx":
        try:
            import openpyxl  # noqa
        except ImportError:
            print()
            print(_t("openpyxl_warn"))
            return

    _checkpoint()
    params = ask_parameters(input_folder)
    params["out_dir"] = out_dir
    offset    = params["offset_V"]
    reference = params["reference"]
    _set_fig_caption(params)

    _checkpoint()
    records = read_all_files(files, pstat)

    _checkpoint()
    cycle = select_cycle(records)

    plot_voltammograms(records, cycle, reference, out_dir, offset, A=params["A"])

    _checkpoint()
    data = process_baselines(records, cycle, reference, out_dir, offset)

    _checkpoint()
    delta_Ep = compute_peak_separation(data)

    _step(9, _t("sec_dEp_B"))
    print()
    print(_t("dEp_review_rs"))
    print()
    plot_delta_Ep(data, delta_Ep, out_dir, reason="Randles")

    Do, Dr, dDo, dDr = compute_randles_sevcik(data, params, out_dir)

    _checkpoint()
    _step(10, _t("sec_dEp_C"))
    print()
    print(_t("dEp_review_ni"))
    print()
    plot_delta_Ep(data, delta_Ep, out_dir, reason="Nicholson")

    k0, dk0 = compute_k0(data, delta_Ep, Do, Dr, params, out_dir)

    _checkpoint()
    save_results(data, delta_Ep, Do, Dr, k0, params, out_dir, out_fmt)
    save_cvs(records, cycle, reference, out_dir, offset, out_fmt)
    save_summary_txt(params, Do, Dr, k0, out_dir, dDo, dDr, dk0)
    show_summary(params, Do, Dr, k0, dDo, dDr, dk0)

    print()
    print(_t("final_counts", ok=len(data["nu"]), sk=len(_SKIPPED_FILES)))
    if _SKIPPED_FILES:
        print()
        print(_t("skipped_header"))
        for _name, _why in _SKIPPED_FILES:
            print(f"     • {_name} — {_why}")

    print()
    _sep()
    print(_t("done"))
    _sep()
    print()
    print(_t("results_in", path=params.get("out_dir", "—")))
    print()
    n_figs = len(plt.get_fignums())
    if n_figs > 0:
        input(_t("press_close_n", n=n_figs))
    else:
        input(_t("press_end"))
    plt.close("all")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print(_t("interrupted"))
        plt.close("all")
