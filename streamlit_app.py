import streamlit as st
import pandas as pd
import snowflake.connector

st.set_page_config(page_title="Avalanche Sentiment Dashboard", layout="wide")

@st.cache_data(ttl=600)
def load_data():
    conn = snowflake.connector.connect(
        user=st.secrets["snowflake"]["user"],
        password=st.secrets["snowflake"]["password"],
        account=st.secrets["snowflake"]["account"],
        warehouse=st.secrets["snowflake"]["warehouse"],
        database=st.secrets["snowflake"]["database"],
        schema=st.secrets["snowflake"]["schema"],
        role=st.secrets["snowflake"]["role"],
    )
    cur = conn.cursor()
    cur.execute("SELECT * FROM REVIEWS_WITH_SENTIMENT")
    df = cur.fetch_pandas_all()
    cur.close()
    conn.close()
    return df

df = load_data()

st.title("🏔️ Avalanche Product Intelligence & Sentiment Dashboard")

# Sidebar Filters
st.sidebar.header("Filter Data")
products = ["All"] + sorted(df["PRODUCT_NAME"].dropna().unique().tolist())
selected_product = st.sidebar.selectbox("Select Product", products)

regions = ["All"] + sorted(df["REGION"].dropna().unique().tolist())
selected_region = st.sidebar.selectbox("Select Region", regions)

min_score = st.sidebar.slider("Minimum Sentiment Score", -1.0, 1.0, -1.0)

filtered_df = df[df["SENTIMENT_SCORE"] >= min_score]
if selected_product != "All":
    filtered_df = filtered_df[filtered_df["PRODUCT_NAME"] == selected_product]
if selected_region != "All":
    filtered_df = filtered_df[filtered_df["REGION"] == selected_region]

# KPI Metrics Row
col_m1, col_m2, col_m3 = st.columns(3)
col_m1.metric("Total Reviews", len(filtered_df))
col_m2.metric("Average Sentiment", f"{filtered_df['SENTIMENT_SCORE'].mean():.2f}" if len(filtered_df) else "N/A")
late_pct = (filtered_df["LATE"].mean() * 100) if len(filtered_df) and filtered_df["LATE"].notna().any() else 0
col_m3.metric("Late Delivery Rate", f"{late_pct:.1f}%")

# Charts
col1, col2 = st.columns(2)
with col1:
    st.subheader("Sentiment Label Distribution")
    if len(filtered_df):
        st.bar_chart(filtered_df["SENTIMENT_LABEL"].value_counts())

with col2:
    st.subheader("Average Sentiment by Shipping Status")
    if "STATUS" in filtered_df.columns and filtered_df["STATUS"].notna().any():
        st.bar_chart(filtered_df.groupby("STATUS")["SENTIMENT_SCORE"].mean())

col3, col4 = st.columns(2)
with col3:
    st.subheader("Average Sentiment by Region")
    if "REGION" in filtered_df.columns and filtered_df["REGION"].notna().any():
        st.bar_chart(filtered_df.groupby("REGION")["SENTIMENT_SCORE"].mean())

with col4:
    st.subheader("Negative Reviews with Delivery Issues")
    issues_df = filtered_df[(filtered_df["SENTIMENT_SCORE"] < 0) & (filtered_df["LATE"] == True)]
    if len(issues_df):
        summary_issues = issues_df.groupby(["REGION", "PRODUCT_NAME"]).size().reset_index(name="ISSUE_COUNT")
        st.dataframe(summary_issues, use_container_width=True)
    else:
        st.info("No late-delivery negative reviews match the current filters.")

# Data Preview
st.subheader("Customer Reviews & Shipping Data Preview")
st.dataframe(filtered_df.head(25), use_container_width=True)

# Interactive Data Assistant Chatbot
st.divider()
st.subheader("💬 Ask the Avalanche Data Assistant")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "table" in msg:
            st.dataframe(msg["table"], use_container_width=True)

if user_q := st.chat_input("Ask a question (e.g., 'Which product has the lowest sentiment?', 'How do late deliveries affect sentiment?')"):
    st.session_state.chat_history.append({"role": "user", "content": user_q})
    with st.chat_message("user"):
        st.markdown(user_q)

    q = user_q.lower()
    reply_text = ""
    reply_table = None

    if "late" in q or "delay" in q or "delivery" in q or "status" in q:
        reply_table = filtered_df.groupby(["STATUS", "LATE"])["SENTIMENT_SCORE"].agg(
            Reviews="count", Avg_Sentiment="mean"
        ).reset_index()
        reply_text = "Here is how delivery status and late shipments impact customer sentiment:"
    elif "region" in q or "where" in q or "geography" in q:
        reply_table = filtered_df.groupby("REGION")["SENTIMENT_SCORE"].agg(
            Reviews="count", Avg_Sentiment="mean"
        ).sort_values("Avg_Sentiment").reset_index()
        worst_region = reply_table.iloc[0]["REGION"]
        reply_text = f"Here is the sentiment breakdown by region. **{worst_region}** currently has the lowest average sentiment:"
    elif "product" in q or "item" in q or "worst" in q or "best" in q:
        reply_table = filtered_df.groupby("PRODUCT_NAME")["SENTIMENT_SCORE"].agg(
            Reviews="count", Avg_Sentiment="mean"
        ).sort_values("Avg_Sentiment").reset_index()
        worst_prod = reply_table.iloc[0]["PRODUCT_NAME"]
        best_prod = reply_table.iloc[-1]["PRODUCT_NAME"]
        reply_text = f"**{best_prod}** has the highest average sentiment, while **{worst_prod}** has the lowest:"
    elif "carrier" in q:
        reply_table = filtered_df.groupby("CARRIER")["SENTIMENT_SCORE"].agg(
            Reviews="count", Avg_Sentiment="mean"
        ).sort_values("Avg_Sentiment").reset_index()
        reply_text = "Here is the sentiment performance grouped by shipping carrier:"
    else:
        avg_s = filtered_df["SENTIMENT_SCORE"].mean()
        pos_c = (filtered_df["SENTIMENT_LABEL"] == "Positive").sum()
        neg_c = (filtered_df["SENTIMENT_LABEL"] == "Negative").sum()
        reply_text = (
            f"Across **{len(filtered_df)}** filtered reviews, the average sentiment score is **{avg_s:.2f}** "
            f"({pos_c} Positive, {neg_c} Negative). Try asking about **products**, **regions**, **carriers**, or **late deliveries**!"
        )

    with st.chat_message("assistant"):
        st.markdown(reply_text)
        if reply_table is not None:
            st.dataframe(reply_table, use_container_width=True)

    msg_entry = {"role": "assistant", "content": reply_text}
    if reply_table is not None:
        msg_entry["table"] = reply_table
    st.session_state.chat_history.append(msg_entry)