import streamlit as st
import runpy

st.set_page_config(layout="wide")

# Center Title
st.markdown(
    """
    <h1 style='text-align: center;'>
        🌍 AI Based Climate Risk Prediction System
    </h1>
    """,
    unsafe_allow_html=True
)

if "page" not in st.session_state:
    st.session_state.page = "home"

# Home Page
if st.session_state.page == "home":

    # Create empty columns for centering
    left_space, col1, gap, col2, right_space = st.columns([1, 2, 0.5, 2, 1])

    with col1:
        st.markdown("### 🧠 Climate Risk")
        if st.button("Risk Analysis Assessment", use_container_width=True):
            st.session_state.page = "project1"
            st.rerun()

    with col2:
        st.markdown("### 🌡️ Climate Analysis")
        if st.button("Satellite Image Climate Analysis", use_container_width=True):
            st.session_state.page = "project2"
            st.rerun()

# Project 1
elif st.session_state.page == "project1":

    if st.button("⬅ Back to Home"):
        st.session_state.page = "home"
        st.rerun()

    runpy.run_path(
        r"C:\Users\ASUS\OneDrive\Pictures\Desktop\climate_risk.py"
    )

# Project 2
elif st.session_state.page == "project2":

    if st.button("⬅ Back to Home"):
        st.session_state.page = "home"
        st.rerun()

    runpy.run_path(
        r"C:\Users\ASUS\OneDrive\Pictures\Desktop\climate_factor.py"
    )