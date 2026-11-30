from pathlib import Path

import streamlit as st

about = Path(__file__).resolve().parents[2] / "docs" / "about_app.md"
st.markdown(about.read_text(encoding="utf-8") if about.exists() else "See README.md")
