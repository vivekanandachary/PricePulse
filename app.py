# Streamlit app for PricePulse
# Run with: streamlit run app.py

import streamlit as st

from train import CATEGORIES, COST_RANGE, train_model, recommend_price

st.set_page_config(page_title="PricePulse", page_icon="💰")
st.title("💰 PricePulse")
st.write("Dynamic pricing recommendations (trained on sample data)")


@st.cache_resource
def load_model():
    return train_model()


with st.spinner("Training model, please wait..."):
    data = load_model()

r = data["results"]
col1, col2, col3 = st.columns(3)
col1.metric("Average error", f"{r['mape']:.1f}%")
col2.metric("MAE", f"{r['mae']:.2f}")
col3.metric("R2 score", f"{r['r2']:.3f}")
st.write("Model used:", data["name"])

st.subheader("Get a price")

category = st.selectbox("Product category", CATEGORIES)
low, high = COST_RANGE[category]
cost = st.number_input("Product cost", min_value=1.0, value=float(high) / 2)
competitor_price = st.number_input("Competitor price", min_value=1.0, value=cost * 1.3)
demand = st.slider("Demand (0 = very low, 100 = very high)", 0, 100, 50)
inventory = st.slider("Items in stock", 0, 500, 250)
month = st.slider("Month", 1, 12, 6)
is_weekend = st.checkbox("Weekend")
weight = st.slider("How much to follow competitor price (%)", 0, 100, 0)

if st.button("Recommend price"):
    row = {
        "category": category,
        "cost": cost,
        "competitor_price": competitor_price,
        "demand": demand,
        "inventory": inventory,
        "month": month,
        "is_weekend": int(is_weekend),
    }
    price = recommend_price(data, row, weight / 100)
    margin = (price - cost) / price * 100

    st.metric("Recommended price", f"{price:.2f}",
              delta=f"{price - competitor_price:.2f} vs competitor")
    st.write(f"Profit margin: {margin:.1f}%")

    if inventory < 50 and demand > 70:
        st.warning("Stock is low and demand is high. Consider restocking.")
    elif inventory > 400 and demand < 30:
        st.info("Lots of stock and low demand. A discount may help.")

st.subheader("What the model looks at")
st.bar_chart(data["importance"])
