#!/usr/bin/env python3
"""
Interfaz web local (Streamlit) para el proyecto Koltin: cohorte sintética, Kaplan–Meier
por grupo de tratamiento y filtro dinámico por edad, con exportación a CSV.

Ejecución (desde la raíz del repo, con el venv activado):

    streamlit run app_koltin.py

Dependencias: streamlit, pandas, numpy, matplotlib, seaborn, lifelines
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from lifelines import KaplanMeierFitter
from lifelines.plotting import add_at_risk_counts

RNG_SEED = 42
N_PACIENTES = 200
SEMANAS_MAX = 104
ORDEN_GRUPOS = ["Control", "Koltin"]


@st.cache_data(show_spinner=False)
def generar_cohorte_koltin(n: int = N_PACIENTES, seed: int = RNG_SEED) -> pd.DataFrame:
    """Replica la simulación del notebook (misma semilla → mismos datos)."""
    rng = np.random.default_rng(seed)
    grupo = rng.choice(["Control", "Koltin"], size=n, replace=True, p=[0.5, 0.5])
    edad = np.clip(rng.normal(62, 11, size=n).round().astype(int), 45, 90)

    base_lambda = 1 / 42
    hazard_ratio = np.where(grupo == "Koltin", 0.72, 1.0)
    age_factor = np.exp((edad - 62) * 0.015)
    scale = 1 / (base_lambda * hazard_ratio * age_factor)

    tiempo_evento = rng.exponential(scale=scale)
    tiempo_censura_dropout = rng.uniform(20, SEMANAS_MAX, size=n)
    tiempo_fin = np.minimum(tiempo_censura_dropout, SEMANAS_MAX)
    semanas_seguimiento = np.minimum(tiempo_evento, tiempo_fin)
    evento = (tiempo_evento <= tiempo_fin).astype(int)

    df_sim = pd.DataFrame(
        {
            "ID": np.arange(1, n + 1, dtype=int),
            "Semanas_Seguimiento": np.round(semanas_seguimiento, 1),
            "Evento_Hospitalizacion": evento,
            "Edad": edad,
            "Grupo_Tratamiento": grupo,
        }
    )
    return df_sim.sample(frac=1, random_state=seed).reset_index(drop=True)


def figura_kaplan_meier(dff: pd.DataFrame, edad_lo: int, edad_hi: int) -> plt.Figure:
    sns.set_theme(style="whitegrid", context="talk", palette="colorblind")
    fig, ax = plt.subplots(figsize=(10, 6.5))
    colors = sns.color_palette("colorblind", n_colors=len(ORDEN_GRUPOS))
    fitters: list[KaplanMeierFitter] = []

    for g, color in zip(ORDEN_GRUPOS, colors):
        sub = dff.loc[dff["Grupo_Tratamiento"] == g]
        if sub.empty:
            continue
        kmf = KaplanMeierFitter(label=f"{g} (n={len(sub)})")
        kmf.fit(sub["Semanas_Seguimiento"], sub["Evento_Hospitalizacion"])
        kmf.plot_survival_function(ax=ax, ci_show=True, color=color, linewidth=2)
        fitters.append(kmf)

    ax.set_xlabel("Semanas desde el inicio del seguimiento")
    ax.set_ylabel("Probabilidad de no hospitalización")
    ax.set_title(f"Kaplan–Meier — edad ∈ [{edad_lo}, {edad_hi}] — N = {len(dff)}")
    ax.set_ylim(0, 1.02)
    ax.legend(loc="best")

    if fitters:
        t_max = float(dff["Semanas_Seguimiento"].max())
        xticks_risk = [
            float(round(x, 1)) for x in np.linspace(0, np.ceil(t_max / 13) * 13, 5)
        ]
        add_at_risk_counts(*fitters, ax=ax, xticks=xticks_risk)
        fig.subplots_adjust(bottom=0.38)
    else:
        fig.tight_layout()

    return fig


def main() -> None:
    st.set_page_config(
        page_title="Koltin — Supervivencia",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.title("Proyecto Koltin — Kaplan–Meier (datos sintéticos)")
    st.caption(
        "Cohorte simulada equivalente al notebook `survival_analysis_koltin.ipynb` "
        f"(semilla {RNG_SEED}, N = {N_PACIENTES})."
    )

    df = generar_cohorte_koltin()

    emin, emax = int(df["Edad"].min()), int(df["Edad"].max())
    st.sidebar.header("Filtros")
    edad_lo, edad_hi = st.sidebar.slider(
        "Rango de edad (años)",
        min_value=emin,
        max_value=emax,
        value=(emin, emax),
        step=1,
        help="Restringe la cohorte antes de ajustar las curvas de supervivencia.",
    )

    dff = df.loc[(df["Edad"] >= edad_lo) & (df["Edad"] <= edad_hi)].copy()

    c1, c2, c3 = st.columns(3)
    c1.metric("Pacientes (filtrados)", len(dff))
    c2.metric("Eventos (filtrados)", int(dff["Evento_Hospitalizacion"].sum()))
    c3.metric(
        "Proporción evento",
        f"{dff['Evento_Hospitalizacion'].mean():.1%}" if len(dff) else "—",
    )

    if len(dff) < 4:
        st.warning("Muy pocos pacientes en el rango seleccionado; amplía el intervalo de edad.")
        st.stop()

    fig = figura_kaplan_meier(dff, edad_lo, edad_hi)
    st.pyplot(fig)
    plt.close(fig)

    st.sidebar.markdown("---")
    st.sidebar.subheader("Exportación CSV")

    csv_filtrado = dff.to_csv(index=False).encode("utf-8")
    st.sidebar.download_button(
        label="Descargar cohorte filtrada (CSV)",
        data=csv_filtrado,
        file_name="koltin_cohorte_filtrada.csv",
        mime="text/csv",
        help="Filas = pacientes en el rango de edad actual; columnas como en el notebook.",
    )

    csv_completo = df.to_csv(index=False).encode("utf-8")
    st.sidebar.download_button(
        label="Descargar cohorte completa (CSV)",
        data=csv_completo,
        file_name="koltin_cohorte_completa.csv",
        mime="text/csv",
    )

    with st.expander("Vista previa (filtrada)"):
        st.dataframe(dff.head(20), use_container_width=True)


if __name__ == "__main__":
    main()
