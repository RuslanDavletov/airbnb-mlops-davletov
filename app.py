"""Анализ и сравнение прогнозов стоимости аренды Airbnb."""

from pathlib import Path
from io import BytesIO

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


ROOT = Path(__file__).resolve().parent
EXAMPLES = ROOT / "examples/predictions"

PREDICTION_COLUMN = "predicted_price"

COLORS = {
    "Reference": "#3178A7",
    "Current": "#D18A45"
}


st.set_page_config(
    page_title="Airbnb | Prediction Analytics",
    layout="wide"
)


# Загрузка и проверка данных

@st.cache_data
def load_predictions(content: bytes):

    df = pd.read_csv(BytesIO(content))

    if PREDICTION_COLUMN not in df.columns:
        raise ValueError(
            f"Отсутствует столбец {PREDICTION_COLUMN}"
        )

    if df.empty:
        raise ValueError("CSV не содержит данных")

    values = pd.to_numeric(
        df[PREDICTION_COLUMN],
        errors="coerce"
    )

    if not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError(
            "Прогнозы содержат пропуски "
            "или некорректные значения"
        )

    return values


# Боковая панель

st.sidebar.header("Данные")

source = st.sidebar.radio(
    "Источник",
    ["Готовые CSV", "Загрузить CSV"]
)

try:

    if source == "Готовые CSV":

        reference = load_predictions(
            (EXAMPLES / "reference.csv").read_bytes()
        )

        current = load_predictions(
            (EXAMPLES / "current.csv").read_bytes()
        )

    else:

        st.sidebar.caption(
            "Обязательный столбец: predicted_price"
        )

        reference_file = st.sidebar.file_uploader(
            "Reference",
            type=["csv"],
            key="reference"
        )

        current_file = st.sidebar.file_uploader(
            "Current",
            type=["csv"],
            key="current"
        )

        if reference_file is None or current_file is None:
            st.title("Airbnb / Prediction Analytics")
            st.info("Загрузите два CSV для сравнения")
            st.stop()

        reference = load_predictions(
            reference_file.getvalue()
        )

        current = load_predictions(
            current_file.getvalue()
        )

except (ValueError, OSError) as error:

    st.error(f"Ошибка загрузки: {error}")
    st.stop()


# Интерактивные настройки графиков

st.sidebar.divider()
st.sidebar.header("Визуализация")

n_bins = st.sidebar.slider(
    "Количество интервалов",
    min_value=10,
    max_value=100,
    value=40,
    step=5
)

upper_percentile = st.sidebar.selectbox(
    "Диапазон гистограммы",
    options=[100, 99, 98, 95, 90],
    index=1,
    format_func=lambda p: (
        "Все значения" if p == 100 else f"До P{p}"
    )
)

hist_mode = st.sidebar.radio(
    "Единица измерения",
    ["Доля объектов, %", "Количество объектов"]
)

show_outliers = st.sidebar.checkbox(
    "Показывать выбросы на Boxplot",
    value=False
)


# Основные KPI

st.title("Airbnb / Prediction Analytics")
st.caption("Сравнение базовой и новой выборок")

st.subheader("Обзор")

st.caption(
    "Показатели Current. "
    "Изменения рассчитаны относительно Reference."
)


def percent_change(base, new):
    if base == 0:
        return None
    return f"{(new / base - 1) * 100:+.1f}%"


col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Объектов",
    f"{len(current):,}".replace(",", " "),
    delta=len(current) - len(reference),
    delta_color="off",
    border=True
)

col2.metric(
    "Средняя цена",
    f"{current.mean():.2f}",
    delta=percent_change(
        reference.mean(),
        current.mean()
    ),
    delta_color="off",
    border=True
)

col3.metric(
    "Медиана",
    f"{current.median():.2f}",
    delta=percent_change(
        reference.median(),
        current.median()
    ),
    delta_color="off",
    border=True
)

col4.metric(
    "P95",
    f"{current.quantile(0.95):.2f}",
    delta=percent_change(
        reference.quantile(0.95),
        current.quantile(0.95)
    ),
    delta_color="off",
    border=True
)


# Визуализация распределений

st.divider()

left, right = st.columns([2, 1])

with left:

    st.subheader("Распределение прогнозов")

    combined = np.concatenate([
        reference.to_numpy(),
        current.to_numpy()
    ])

    lower = combined.min()

    upper = np.percentile(
        combined,
        upper_percentile
    )

    edges = np.histogram_bin_edges(
        [lower, upper],
        bins=n_bins
    )

    centers = (edges[:-1] + edges[1:]) / 2

    fig = go.Figure()

    for name, values in [
        ("Reference", reference),
        ("Current", current)
    ]:

        counts, _ = np.histogram(
            values,
            bins=edges
        )

        if hist_mode == "Доля объектов, %":
            heights = counts / len(values) * 100
            value_format = ".2f"
        else:
            heights = counts
            value_format = ".0f"

        customdata = np.column_stack([
            edges[:-1],
            edges[1:],
            counts
        ])

        fig.add_trace(
            go.Bar(
                x=centers,
                y=heights,
                width=np.diff(edges),
                name=name,
                marker_color=COLORS[name],
                opacity=0.60,
                customdata=customdata,
                hovertemplate=(
                    "Цена: %{customdata[0]:.2f} — "
                    "%{customdata[1]:.2f}<br>"
                    f"Значение: %{{y:{value_format}}}<br>"
                    "Объектов: %{customdata[2]:.0f}"
                    "<extra>%{fullData.name}</extra>"
                )
            )
        )

    fig.update_layout(
        barmode="overlay",
        xaxis_title="Прогнозируемая цена",
        yaxis_title=hist_mode,
        height=420,
        legend=dict(
            orientation="h",
            y=1.12
        ),
        margin=dict(
            l=10,
            r=10,
            t=50,
            b=10
        )
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

    if upper_percentile < 100:

        ref_share = (reference <= upper).mean() * 100
        cur_share = (current <= upper).mean() * 100

        st.caption(
            f"Отображение до P{upper_percentile} "
            f"объединённой выборки ({upper:.2f}). "
            f"Видимая доля: Reference — {ref_share:.1f}%, "
            f"Current — {cur_share:.1f}%."
        )


with right:

    st.subheader("Разброс цен")

    fig = go.Figure()

    for name, values in [
        ("Reference", reference),
        ("Current", current)
    ]:

        fig.add_trace(
            go.Box(
                y=values,
                name=name,
                marker_color=COLORS[name],
                boxpoints="outliers" if show_outliers else False,
                boxmean=True
            )
        )

    fig.update_layout(
        yaxis_title="Прогнозируемая цена",
        height=420,
        showlegend=False,
        margin=dict(
            l=10,
            r=10,
            t=50,
            b=10
        )
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

    st.caption(
        "Boxplot построен по полным выборкам."
    )


# Сравнение статистик

st.divider()
st.subheader("Сравнение статистик")

statistics = pd.DataFrame({
    "Reference": reference.describe(
        percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]
    ),
    "Current": current.describe(
        percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]
    )
})

statistics["Изменение"] = (
    statistics["Current"]
    - statistics["Reference"]
)

statistics["Изменение, %"] = (
    statistics["Изменение"]
    .div(statistics["Reference"].replace(0, np.nan))
    * 100
)

statistics = statistics.rename(index={
    "count": "Количество",
    "mean": "Среднее",
    "std": "Стандартное отклонение",
    "min": "Минимум",
    "5%": "P5",
    "25%": "P25",
    "50%": "Медиана",
    "75%": "P75",
    "95%": "P95",
    "max": "Максимум"
})

st.dataframe(
    statistics.round(2),
    width="stretch"
)

st.download_button(
    "Скачать сравнительную статистику",
    data=statistics.to_csv().encode("utf-8-sig"),
    file_name="prediction_comparison.csv",
    mime="text/csv"
)

st.caption(
    "Все статистики рассчитаны по полным выборкам. "
    "Изменение распределения прогнозов не является "
    "доказательством ухудшения качества модели."
)


# Просмотр исходных данных

with st.expander("Просмотр загруженных данных"):

    col1, col2 = st.columns(2)

    with col1:

        st.write(f"Reference · {len(reference)} объектов")

        st.dataframe(
            reference.to_frame(
                name=PREDICTION_COLUMN
            ),
            hide_index=True,
            width="stretch"
        )

    with col2:

        st.write(f"Current · {len(current)} объектов")

        st.dataframe(
            current.to_frame(
                name=PREDICTION_COLUMN
            ),
            hide_index=True,
            width="stretch"
        )