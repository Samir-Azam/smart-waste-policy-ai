import os
import pandas as pd
import streamlit as st
import plotly.express as px
from sklearn.ensemble import RandomForestRegressor
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
import tempfile

# ------------------ PAGE CONFIG ------------------
st.set_page_config(
    page_title="Smart Waste Policy Intelligence",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ------------------ SUBTLE STYLES ------------------
st.markdown(
    """
    <style>
    body {
        font-family: "Segoe UI", sans-serif;
    }
    div[data-testid="metric-container"] {
        background-color: #E8F5E9;
        padding: 18px;
        border-radius: 12px;
        transition: transform 0.2s ease-in-out;
    }
    div[data-testid="metric-container"]:hover {
        transform: translateY(-3px);
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ------------------ HEADER ------------------
st.title("Smart Waste Policy Intelligence")
st.caption("AI-powered decision support for sustainable urban waste management")

# ------------------ LOAD DATA ------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "daily_waste_with_policy.csv")

df = pd.read_csv(DATA_PATH)
df["ticket_date"] = pd.to_datetime(df["ticket_date"])

# ------------------ SIDEBAR ------------------
st.sidebar.header("Policy Controls")

city = st.sidebar.selectbox("Select City", df["area"].unique())
plastic_ban = st.sidebar.checkbox("Plastic Ban")
awareness = st.sidebar.checkbox("Awareness Campaign")
fine_amount = st.sidebar.selectbox("Fine Amount (₹)", [0, 500, 1000])


# ------------------ FILTER DATA ------------------ #
city_df = df[df["area"] == city].copy()

features = [
    "year", "month", "day", "day_of_week",
    "plastic_ban", "awareness_campaign", "fine_amount"
]

X = city_df[features]
y = city_df["net_weight_kg"]

# ------------------ MODEL ------------------
model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X, y)

# ------------------ COUNTERFACTUAL SCENARIOS ------------------
baseline_df = city_df.copy()
baseline_df[["plastic_ban", "awareness_campaign", "fine_amount"]] = 0
baseline_df["predicted_waste"] = model.predict(baseline_df[features])

policy_df = city_df.copy()
policy_df["plastic_ban"] = int(plastic_ban)
policy_df["awareness_campaign"] = int(awareness)
policy_df["fine_amount"] = fine_amount
policy_df["predicted_waste"] = model.predict(policy_df[features])

impact = baseline_df["predicted_waste"].mean() - policy_df["predicted_waste"].mean()

# ------------------ KPIs ------------------
k1, k2, k3 = st.columns(3)

k1.metric("Avg Daily Waste (Baseline)", f"{baseline_df['predicted_waste'].mean():.0f} kg")
k2.metric("Avg Daily Waste (With Policy)", f"{policy_df['predicted_waste'].mean():.0f} kg")
k3.metric("Estimated Change", f"{impact:.1f} kg")

# ------------------ TREND CHART ------------------
st.subheader("Predicted Waste Trend")

line_fig = px.line(
    pd.concat([
        baseline_df.assign(Scenario="Baseline"),
        policy_df.assign(Scenario="Policy Applied")
    ]),
    x="ticket_date",
    y="predicted_waste",
    color="Scenario",
    labels={"predicted_waste": "Waste (kg)", "ticket_date": "Date"},
)

st.plotly_chart(line_fig, use_container_width=True)

# ------------------ POLICY DISTRIBUTION ------------------
st.subheader("Selected Policy Configuration")

pie_df = pd.DataFrame({
    "Policy": ["Plastic Ban", "Awareness Campaign", "Fine Applied"],
    "Status": [int(plastic_ban), int(awareness), int(fine_amount > 0)]
})

pie_fig = px.pie(pie_df, names="Policy", values="Status", hole=0.45)
st.plotly_chart(pie_fig, use_container_width=True)

# ================== BOTTOM SECTION ==================

st.markdown("---")

# ------------------ AI RECOMMENDATION ------------------
st.subheader("AI-Recommended Policy Strategy")

policy_scenarios = [
    ("No Policy", 0, 0, 0),
    ("Plastic Ban Only", 1, 0, 0),
    ("Awareness Only", 0, 1, 0),
    ("High Fine (₹1000)", 0, 0, 1000),
    ("Plastic Ban + Awareness", 1, 1, 0),
    ("All Policies Combined", 1, 1, 1000),
]

results = []

for name, pb, aw, fine in policy_scenarios:
    temp = city_df.copy()
    temp["plastic_ban"] = pb
    temp["awareness_campaign"] = aw
    temp["fine_amount"] = fine
    pred = model.predict(temp[features]).mean()
    results.append((name, pred))

best_policy = min(results, key=lambda x: x[1])

st.write(
    f"**Recommended Policy:** {best_policy[0]}\n\n"
    f"**Predicted Average Waste:** {best_policy[1]:.0f} kg/day"
)

# ------------------ AI EXPLANATION ------------------
st.subheader("AI Explanation")

if impact > 0:
    st.success(
        f"The AI model estimates a potential reduction of approximately "
        f"{impact:.1f} kg/day under the selected policy configuration."
    )
elif impact < 0:
    st.warning(
        f"The model predicts an increase of approximately {abs(impact):.1f} kg/day. "
        "This may occur due to correlations in historical data rather than direct causality."
    )
else:
    st.info("The AI model predicts no significant change for the selected configuration.")

# ------------------ PDF REPORT ------------------
def generate_policy_report(city, impact, best_policy):
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
    c = canvas.Canvas(temp_file.name, pagesize=A4)
    width, height = A4

    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, height - 50, "Smart Waste Policy Intelligence Report")

    c.setFont("Helvetica", 11)
    c.drawString(50, height - 100, f"City: {city}")
    c.drawString(50, height - 130, f"AI Recommended Policy: {best_policy[0]}")
    c.drawString(50, height - 160, f"Predicted Waste: {best_policy[1]:.0f} kg/day")
    c.drawString(50, height - 190, f"Estimated Impact: {impact:.1f} kg/day")

    c.drawString(
        50, height - 240,
        "This report was generated using AI-based counterfactual policy simulation."
    )

    c.showPage()
    c.save()
    return temp_file.name

st.subheader("Download Policy Report")

pdf_path = generate_policy_report(city, impact, best_policy)

with open(pdf_path, "rb") as f:
    st.download_button(
        "Download AI Policy Report (PDF)",
        data=f,
        file_name=f"{city}_policy_report.pdf",
        mime="application/pdf"
    )
