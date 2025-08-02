# ui/menu.py

import streamlit as st

def display_sidebar():
    st.sidebar.title("📂 Navigation")

    # Preferences
    st.sidebar.markdown("### 🔧 Preferences")
    st.sidebar.checkbox("Enable AI Analysis", value=True, key="use_ai")

    # GPT Model
    AVAILABLE_MODELS = ["gpt-3.5-turbo", "gpt-4", "gpt-4o"]
    DEFAULT_MODEL = "gpt-3.5-turbo"
    st.sidebar.selectbox(
        "🤖 Select GPT Model",
        AVAILABLE_MODELS,
        index=AVAILABLE_MODELS.index(st.session_state.get("gpt_model", DEFAULT_MODEL)),
        key="gpt_model"
    )

    selected_option = st.sidebar.radio(
        "Choose Option",
        [
            "-- Select an Action --",
            "Premarket Scan",
            "Scan Market",
            "Risk Allocation",
            "Generate Profit Plan",
            "GPT Market Summary",
            "🧠 View Training Logs"
        ]
    )

    # Show only the appropriate scan button
    if selected_option == "Premarket Scan":
        st.session_state.run_premarket_now = False

        if st.sidebar.button("Scan Premarket"):
            st.session_state.run_premarket_now = True
        else:
            st.session_state.run_premarket_now = False

    if selected_option == "Scan Market":
        st.sidebar.subheader("Market Scan Filters")

        # Filter sliders (store in session state)
        st.session_state.price_range = st.sidebar.slider("Price Range ($)", 1.0, 500.0, (5.0, 50.0), step=0.5)
        st.session_state.min_volume = st.sidebar.slider("Minimum Volume", 100_000, 5_000_000, 500_000, step=100_000)
        st.session_state.min_volatility = st.sidebar.slider("Minimum Volatility (%)", 0.5, 10.0, 2.0, step=0.1)

        # ✅ Ensure the session key is always initialized
        if "run_market_now" not in st.session_state:
            st.session_state.run_market_now = False

        # ✅ Update only if the user clicks the button
        if st.sidebar.button("Run Market Scan"):
            st.session_state.run_market_now = True


    return selected_option

