import streamlit as st
from pathlib import Path

def load_custom_css():
    """Injects custom CSS styling into Streamlit."""
    css_path = Path(__file__).resolve().parent.parent / "assets" / "custom.css"
    if css_path.exists():
        with open(css_path, "r", encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

def render_soc_header(page_title: str, page_description: str):
    """Renders the standard top SOC Security status header without emojis."""
    load_custom_css()
    
    st.markdown(f"""
    <div style="display: flex; justify-content: space-between; align-items: center; padding: 0.75rem 1.25rem; background: rgba(17, 24, 39, 0.85); border-radius: 12px; border: 1px solid rgba(55, 65, 81, 0.7); margin-bottom: 1.5rem;">
        <div>
            <div style="display: flex; align-items: center; gap: 8px;">
                <span class="pulse-active"></span>
                <span style="font-size: 0.8rem; font-weight: 700; color: #10B981; letter-spacing: 1px;">ANSA SOC ENGINE: ACTIVE</span>
            </div>
            <h2 style="margin: 0.25rem 0 0 0; font-size: 1.6rem; font-weight: 800; background: linear-gradient(90deg, #FFFFFF, #9CA3AF); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">{page_title}</h2>
            <p style="margin: 0; font-size: 0.85rem; color: #9CA3AF;">{page_description}</p>
        </div>
        <div style="display: flex; gap: 12px; text-align: right;">
            <div style="background: rgba(31, 41, 55, 0.6); padding: 0.4rem 0.8rem; border-radius: 8px; border: 1px solid rgba(75, 85, 99, 0.4);">
                <div style="font-size: 0.7rem; color: #9CA3AF; text-transform: uppercase;">Engine Mode</div>
                <div style="font-size: 0.85rem; font-weight: 700; color: #06B6D4;">Hybrid XAI v1.0</div>
            </div>
            <div style="background: rgba(31, 41, 55, 0.6); padding: 0.4rem 0.8rem; border-radius: 8px; border: 1px solid rgba(75, 85, 99, 0.4);">
                <div style="font-size: 0.7rem; color: #9CA3AF; text-transform: uppercase;">Defense Mode</div>
                <div style="font-size: 0.85rem; font-weight: 700; color: #10B981;">Adversarial Robust</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
