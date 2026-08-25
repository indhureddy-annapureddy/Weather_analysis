import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os

# Optional Generative AI
try:
    from dotenv import load_dotenv
    from openai import OpenAI
    load_dotenv()
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Weather Analysis Dashboard",
    page_icon="🌤️",
    layout="wide"
)


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

.main {
    background-color: #f5f7fa;
}

.title {
    font-size: 42px;
    font-weight: bold;
    color: #1f4e79;
    text-align: center;
}

.subtitle {
    text-align: center;
    color: #555;
    font-size: 18px;
    margin-bottom: 30px;
}

.metric-card {
    background-color: white;
    padding: 20px;
    border-radius: 12px;
    box-shadow: 0px 2px 8px rgba(0,0,0,0.1);
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# TITLE
# =========================================================

st.markdown(
    '<div class="title">🌤️ Weather Analysis Dashboard</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Weather Data Analysis using Pandas, NumPy, Plotly and Generative AI'
    '</div>',
    unsafe_allow_html=True
)


# =========================================================
# LOAD DATA
# =========================================================

@st.cache_data
def load_data():

    data = pd.read_csv("weather_data.csv")

    data["Date"] = pd.to_datetime(data["Date"])

    return data


try:
    df = load_data()

except FileNotFoundError:

    st.error(
        "weather_data.csv was not found. "
        "Please place the CSV file in the same folder as app.py."
    )

    st.stop()


# =========================================================
# DATA CLEANING
# =========================================================

# Remove duplicate rows
df = df.drop_duplicates()

# Numerical columns
numeric_columns = [
    "Temperature",
    "Humidity",
    "Rainfall",
    "WindSpeed",
    "Pressure"
]

# Fill missing numerical values
for column in numeric_columns:

    if df[column].isnull().any():

        df[column] = df[column].fillna(
            df[column].mean()
        )


# Fill missing weather conditions
df["Condition"] = df["Condition"].fillna("Unknown")


# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.title("⚙️ Dashboard Controls")

st.sidebar.subheader("Date Filter")

min_date = df["Date"].min().date()
max_date = df["Date"].max().date()

date_range = st.sidebar.date_input(
    "Select date range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)


# =========================================================
# FILTER DATA
# =========================================================

if len(date_range) == 2:

    start_date = pd.to_datetime(date_range[0])
    end_date = pd.to_datetime(date_range[1])

    filtered_df = df[
        (df["Date"] >= start_date)
        &
        (df["Date"] <= end_date)
    ]

else:

    filtered_df = df.copy()


# =========================================================
# SIDEBAR CONDITION FILTER
# =========================================================

conditions = sorted(
    filtered_df["Condition"].unique()
)

selected_conditions = st.sidebar.multiselect(
    "Weather Condition",
    conditions,
    default=conditions
)

if selected_conditions:

    filtered_df = filtered_df[
        filtered_df["Condition"].isin(
            selected_conditions
        )
    ]


# =========================================================
# CHECK DATA
# =========================================================

if filtered_df.empty:

    st.warning(
        "No data available for the selected filters."
    )

    st.stop()


# =========================================================
# CALCULATIONS
# =========================================================

average_temperature = np.mean(
    filtered_df["Temperature"]
)

maximum_temperature = np.max(
    filtered_df["Temperature"]
)

minimum_temperature = np.min(
    filtered_df["Temperature"]
)

average_humidity = np.mean(
    filtered_df["Humidity"]
)

total_rainfall = np.sum(
    filtered_df["Rainfall"]
)

average_wind_speed = np.mean(
    filtered_df["WindSpeed"]
)

average_pressure = np.mean(
    filtered_df["Pressure"]
)

temperature_std = np.std(
    filtered_df["Temperature"]
)


# =========================================================
# IMPORTANT DAYS
# =========================================================

hottest_day = filtered_df.loc[
    filtered_df["Temperature"].idxmax()
]

coldest_day = filtered_df.loc[
    filtered_df["Temperature"].idxmin()
]

rainiest_day = filtered_df.loc[
    filtered_df["Rainfall"].idxmax()
]


# =========================================================
# DASHBOARD METRICS
# =========================================================

st.subheader("📊 Weather Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:

    st.metric(
        "🌡️ Avg Temperature",
        f"{average_temperature:.2f} °C"
    )

with col2:

    st.metric(
        "🔥 Maximum Temperature",
        f"{maximum_temperature:.2f} °C"
    )

with col3:

    st.metric(
        "❄️ Minimum Temperature",
        f"{minimum_temperature:.2f} °C"
    )

with col4:

    st.metric(
        "💧 Average Humidity",
        f"{average_humidity:.2f}%"
    )


col5, col6, col7, col8 = st.columns(4)

with col5:

    st.metric(
        "🌧️ Total Rainfall",
        f"{total_rainfall:.2f} mm"
    )

with col6:

    st.metric(
        "💨 Avg Wind Speed",
        f"{average_wind_speed:.2f} km/h"
    )

with col7:

    st.metric(
        "🌀 Avg Pressure",
        f"{average_pressure:.2f} hPa"
    )

with col8:

    st.metric(
        "📈 Temperature Std Dev",
        f"{temperature_std:.2f}"
    )


# =========================================================
# TABS
# =========================================================

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📈 Trends",
    "🌧️ Rainfall",
    "📊 Statistics",
    "🗃️ Data",
    "🤖 AI Report"
])


# =========================================================
# TAB 1 - TRENDS
# =========================================================

with tab1:

    st.subheader("🌡️ Temperature Trend")

    fig_temp = px.line(
        filtered_df,
        x="Date",
        y="Temperature",
        markers=True,
        title="Daily Temperature",
        color_discrete_sequence=["red"]
    )

    fig_temp.update_layout(
        xaxis_title="Date",
        yaxis_title="Temperature (°C)"
    )

    st.plotly_chart(
        fig_temp,
        use_container_width=True
    )


    st.subheader("💧 Humidity Trend")

    fig_humidity = px.line(
        filtered_df,
        x="Date",
        y="Humidity",
        markers=True,
        title="Daily Humidity",
        color_discrete_sequence=["green"]
    )

    fig_humidity.update_layout(
        xaxis_title="Date",
        yaxis_title="Humidity (%)"
    )

    st.plotly_chart(
        fig_humidity,
        use_container_width=True
    )


    st.subheader("🌡️ Temperature vs Humidity")

    fig_scatter = px.scatter(
        filtered_df,
        x="Temperature",
        y="Humidity",
        color="Condition",
        size="Rainfall",
        hover_data=["Date"],
        title="Temperature vs Humidity"
    )

    st.plotly_chart(
        fig_scatter,
        use_container_width=True
    )


# =========================================================
# TAB 2 - RAINFALL
# =========================================================

with tab2:

    st.subheader("🌧️ Rainfall Analysis")

    fig_rain = px.bar(
        filtered_df,
        x="Date",
        y="Rainfall",
        color="Rainfall",
        title="Daily Rainfall",
        color_continuous_scale="Blues"
    )

    fig_rain.update_layout(
        xaxis_title="Date",
        yaxis_title="Rainfall (mm)"
    )

    st.plotly_chart(
        fig_rain,
        use_container_width=True
    )


    st.subheader("🌤️ Weather Condition Distribution")

    condition_count = (
        filtered_df["Condition"]
        .value_counts()
        .reset_index()
    )

    condition_count.columns = [
        "Condition",
        "Count"
    ]

    fig_condition = px.pie(
        condition_count,
        names="Condition",
        values="Count",
        title="Weather Conditions"
    )

    st.plotly_chart(
        fig_condition,
        use_container_width=True
    )


# =========================================================
# TAB 3 - STATISTICS
# =========================================================

with tab3:

    st.subheader("📊 Statistical Analysis")

    statistics = pd.DataFrame({

        "Parameter": [
            "Temperature",
            "Humidity",
            "Rainfall",
            "Wind Speed",
            "Pressure"
        ],

        "Mean": [
            filtered_df["Temperature"].mean(),
            filtered_df["Humidity"].mean(),
            filtered_df["Rainfall"].mean(),
            filtered_df["WindSpeed"].mean(),
            filtered_df["Pressure"].mean()
        ],

        "Minimum": [
            filtered_df["Temperature"].min(),
            filtered_df["Humidity"].min(),
            filtered_df["Rainfall"].min(),
            filtered_df["WindSpeed"].min(),
            filtered_df["Pressure"].min()
        ],

        "Maximum": [
            filtered_df["Temperature"].max(),
            filtered_df["Humidity"].max(),
            filtered_df["Rainfall"].max(),
            filtered_df["WindSpeed"].max(),
            filtered_df["Pressure"].max()
        ],

        "Standard Deviation": [
            filtered_df["Temperature"].std(),
            filtered_df["Humidity"].std(),
            filtered_df["Rainfall"].std(),
            filtered_df["WindSpeed"].std(),
            filtered_df["Pressure"].std()
        ]
    })

    st.dataframe(
        statistics.round(2),
        use_container_width=True
    )


    # Correlation

    st.subheader("🔗 Correlation Heatmap")

    correlation_columns = [
        "Temperature",
        "Humidity",
        "Rainfall",
        "WindSpeed",
        "Pressure"
    ]

    correlation = filtered_df[
        correlation_columns
    ].corr()

    fig_heatmap = px.imshow(
        correlation,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        title="Weather Parameter Correlation"
    )

    st.plotly_chart(
        fig_heatmap,
        use_container_width=True
    )


# =========================================================
# TAB 4 - DATA
# =========================================================

with tab4:

    st.subheader("🗃️ Weather Dataset")

    st.dataframe(
        filtered_df,
        use_container_width=True,
        hide_index=True
    )


    st.subheader("🔥 Hottest Day")

    st.write(
        hottest_day
    )


    st.subheader("❄️ Coldest Day")

    st.write(
        coldest_day
    )


    st.subheader("🌧️ Rainiest Day")

    st.write(
        rainiest_day
    )


    # Download button

    csv = filtered_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="⬇️ Download Filtered Data",
        data=csv,
        file_name="filtered_weather_data.csv",
        mime="text/csv"
    )


# =========================================================
# TAB 5 - GENERATIVE AI
# =========================================================

with tab5:

    st.subheader("🤖 Generative AI Weather Report")

    st.write(
        "The AI analyzes the statistical results and "
        "generates a natural-language weather report."
    )


    # Create summary

    most_common_condition = (
        filtered_df["Condition"]
        .value_counts()
        .idxmax()
    )

    ai_summary = f"""
WEATHER ANALYSIS RESULTS

Number of records:
{len(filtered_df)}

Average temperature:
{average_temperature:.2f} °C

Maximum temperature:
{maximum_temperature:.2f} °C

Minimum temperature:
{minimum_temperature:.2f} °C

Average humidity:
{average_humidity:.2f} %

Total rainfall:
{total_rainfall:.2f} mm

Average wind speed:
{average_wind_speed:.2f} km/h

Average pressure:
{average_pressure:.2f} hPa

Temperature standard deviation:
{temperature_std:.2f}

Most common weather condition:
{most_common_condition}

Hottest day:
{hottest_day["Date"].date()}
with temperature {hottest_day["Temperature"]} °C

Coldest day:
{coldest_day["Date"].date()}
with temperature {coldest_day["Temperature"]} °C

Rainiest day:
{rainiest_day["Date"].date()}
with rainfall {rainiest_day["Rainfall"]} mm
"""


    st.text_area(
        "Statistics sent to AI",
        ai_summary,
        height=300
    )


    # -----------------------------------------------------
    # AI GENERATION
    # -----------------------------------------------------

    if st.button(
        "🤖 Generate AI Weather Report"
    ):

        if not OPENAI_AVAILABLE:

            st.warning(
                "OpenAI package is not installed. "
                "Install it using: pip install openai python-dotenv"
            )

        else:

            api_key = os.getenv(
                "OPENAI_API_KEY"
            )

            if not api_key:

                st.error(
                    "OPENAI_API_KEY is not configured. "
                    "Add it to your environment or .env file."
                )

            else:

                try:

                    client = OpenAI(
                        api_key=api_key
                    )

                    prompt = f"""
You are a weather data analyst.

Analyze the following weather statistics.

{ai_summary}

Generate a concise report containing:

1. Overall weather summary
2. Temperature analysis
3. Rainfall analysis
4. Humidity analysis
5. Important observations
6. Final conclusion

Use only the supplied data.
Do not invent values.
"""

                    with st.spinner(
                        "Generating AI report..."
                    ):

                        response = client.responses.create(
                            model="YOUR_MODEL_NAME",
                            input=prompt
                        )

                    st.success(
                        "AI report generated successfully!"
                    )

                    st.markdown(
                        response.output_text
                    )

                except Exception as e:

                    st.error(
                        f"AI error: {e}"
                    )


# =========================================================
# FOOTER
# =========================================================

st.markdown("---")

st.markdown(
    """
<div style="text-align:center">

<strong>Weather Analysis Mini Project</strong><br>

Built using Python • Pandas • NumPy • Plotly • Streamlit • Generative AI

</div>
""",
    unsafe_allow_html=True
)
