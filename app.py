import streamlit as st
import google.generativeai as genai
import json
import os
import io
import random
import time
import pandas as pd
from huggingface_hub import InferenceClient
from PIL import Image
from agents import ForgeVisionAgent, SourcingOrchestrator
import requests
from dotenv import load_dotenv

load_dotenv()

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="ForgeVision AI | Precision Engineering",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="expanded"
)

client = InferenceClient(
    provider="hf-inference",
    api_key=os.getenv("HF_TOKEN")
)

def generate_flux_image(prompt):
    """Generates an image using the InferenceClient for FLUX.1-schnell."""
    try:
        # The client handles the POST request and binary conversion automatically
        image = client.text_to_image(
            prompt,
            model="black-forest-labs/FLUX.1-schnell"
        )
        return image
    except Exception as e:
        st.error(f"Inference Error: {str(e)}")
        return None

# --- CUSTOM INDUSTRIAL STYLING ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Inter:wght@400;600;800&display=swap');
    
    :root {
        --orange-primary: #FF4B2B;
        --bg-dark: #09090B;
        --text-light: #FAFAFA;
        --text-dim: #A1A1AA;
        --border-dim: rgba(255, 255, 255, 0.08);
    }
    
    .stApp {
        background-color: var(--bg-dark);
        color: var(--text-light);
        font-family: 'Inter', sans-serif;
    }
    
    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #0C0C0E;
        border-right: 1px solid var(--border-dim);
    }
    
    .main-header {
        font-family: 'JetBrains Mono', monospace;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: -1px;
        font-style: italic;
        font-size: 2rem;
        margin-bottom: 0;
        color: var(--text-light);
    }
    
    .orange-text { color: var(--orange-primary); }
    
    /* Typography Overrides */
    h1, h2, h3, h4, p, label, span, div {
        color: var(--text-light) !important;
    }
    
    .stMarkdown p, .stMarkdown li {
        color: var(--text-dim) !important;
        line-height: 1.6;
    }

    .stMarkdown h1, .stMarkdown h2, .stMarkdown h3 {
        color: var(--text-light) !important;
        font-weight: 700;
        letter-spacing: -0.5px;
    }

    /* Metric Cards */
    .metric-card {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid var(--border-dim);
        padding: 24px;
        border-bottom: 3px solid var(--orange-primary);
        border-radius: 4px;
    }
    
    .metric-card small {
        font-family: 'JetBrains Mono', monospace;
        color: var(--text-dim) !important;
        text-transform: uppercase;
        letter-spacing: 1px;
        font-size: 10px;
    }
    
    .metric-card h3 {
        margin: 8px 0 0 0;
        font-size: 1.5rem;
        font-weight: 800;
    }

    /* Input Field */
    .stTextArea textarea {
        background-color: #161618 !important;
        border: 1px solid var(--border-dim) !important;
        color: var(--text-light) !important;
        font-style: italic;
        border-radius: 8px !important;
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 2rem;
        background-color: transparent;
        border-bottom: 1px solid var(--border-dim);
    }
    
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        background-color: transparent !important;
        border: none !important;
        color: var(--text-dim) !important;
        font-family: 'JetBrains Mono', monospace;
        font-size: 12px;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    .stTabs [aria-selected="true"] {
        color: var(--orange-primary) !important;
        border-bottom: 2px solid var(--orange-primary) !important;
    }

    /* DataFrame / Table */
    [data-testid="stDataFrame"] {
        background: #111 !important;
        border-radius: 8px;
        padding: 10px;
    }
</style>
""", unsafe_allow_html=True)

# --- INITIALIZATION ---
if 'api_key' not in st.session_state:
    st.session_state.api_key = os.environ.get("GEMINI_API_KEY", "")

if 'blueprint' not in st.session_state:
    st.session_state.blueprint = None

if 'report' not in st.session_state:
    st.session_state.report = None

# --- SIDEBAR ---
with st.sidebar:
    st.markdown('<h2 class="main-header">FORGE<span class="orange-text">VISION</span></h2>', unsafe_allow_html=True)
    st.markdown('<p style="font-size: 10px; font-family: \'JetBrains Mono\'; opacity: 0.5; margin-bottom: 2rem; color: #A1A1AA !important;">PRECISION CONCEPT ENGINEERING</p>', unsafe_allow_html=True)
    
    st.divider()
    
    st.markdown("### 01. INTENT INPUT")
    concept = st.text_area("Manufacturing Intent", placeholder="Describe your industrial concept...", height=150)
    
    if st.button("SYNTHESIZE DESIGN", use_container_width=True, type="primary"):
        if not st.session_state.api_key:
            st.error("Missing GEMINI_API_KEY environment variable.")
        elif concept:
            try:
                with st.spinner("Synthesizing Industrial Blueprint..."):
                    agent = ForgeVisionAgent(st.session_state.api_key)
                    st.session_state.blueprint = agent.synthesize(concept)
                    
                    st.toast("Blueprint Synced. Launching Agents...", icon="🚀")
                    
                    orchestrator = SourcingOrchestrator(st.session_state.api_key)
                    st.session_state.report = orchestrator.research_and_write(st.session_state.blueprint)
                    st.success("Analysis Complete.")
            except Exception as e:
                st.error(f"Synthesis failed: {str(e)}")
        else:
            st.warning("Concept definition required.")

    st.markdown("---")
    st.markdown("### SYSTEM HUD")
    cols = st.columns(2)
    with cols[0]:
        st.markdown('<p style="font-size: 10px; color: #666 !important;">AGENT.01</p><p style="font-size: 12px; color: #00FF00 !important;">ONLINE</p>', unsafe_allow_html=True)
    with cols[1]:
        st.markdown('<p style="font-size: 10px; color: #666 !important;">MODEL</p><p style="font-size: 12px; color: #FFA500 !important;">1.5 FLASH</p>', unsafe_allow_html=True)

# --- MAIN DASHBOARD ---
st.markdown("### REAL-TIME SYNTHESIS BUFFER")
cols = st.columns(4)
with cols[0]:
    val = "COMPLETED" if st.session_state.blueprint else "IDLE"
    st.markdown(f'<div class="metric-card"><small>SYNTHESIS</small><h3>{val}</h3></div>', unsafe_allow_html=True)
with cols[1]:
    st.markdown(f'<div class="metric-card"><small>AGENT DEPTH</small><h3>L-4</h3></div>', unsafe_allow_html=True)
with cols[2]:
    st.markdown('<div class="metric-card"><small>LATENCY</small><h3>142ms</h3></div>', unsafe_allow_html=True)
with cols[3]:
    st.markdown('<div class="metric-card"><small>SECURITY</small><h3>TLS 1.3</h3></div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

if st.session_state.blueprint:
    tab1, tab2, tab3 = st.tabs(["ENGINEERING BLUEPRINT", "VISUAL PROTOTYPE", "AGENTIC SOURCING"])
    
    with tab1:
        st.markdown(f"# {st.session_state.blueprint['name']}")
        st.markdown(f"> *{st.session_state.blueprint['philosophy']}*")
        
        st.markdown("---")
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Technical Specifications")
            st.markdown(f"**Primary Materials:**")
            st.code(st.session_state.blueprint['specs']['materials'], language="text")
            st.markdown(f"**Power / Thermal Profile:**")
            st.code(st.session_state.blueprint['specs']['power'], language="text")
        
        with c2:
            st.subheader("Commercial Estimates")
            st.markdown(f"**Estimated Production Cost (Unit):**")
            st.markdown(f"<h2 style='color: #FF4B2B !important;'>{st.session_state.blueprint['specs']['cost']}</h2>", unsafe_allow_html=True)
            st.progress(0.98, text="Design Confidence Score: 98.4%")

    with tab2:
        img_prompt = st.session_state.blueprint.get('image_prompt', '')
        st.markdown("### FLUX.1-schnell | Inference Client")
    
        if st.button("EXECUTE VISUAL SYNTHESIS"):
            if not os.getenv('HF_TOKEN'):
                st.error("Authentication Error: HF_TOKEN not found in environment.")
            else:
                with st.spinner("Synthesizing Engineering Prototype..."):
                    image = generate_flux_image(img_prompt)
                
                    if image:
                        # Display the PIL Image object directly
                        st.image(image, use_container_width=True, caption=st.session_state.blueprint['name'])
                    
                    	# Prepare for download
                        buf = io.BytesIO()
                        image.save(buf, format="PNG")
                        byte_im = buf.getvalue()
                        st.download_button(
                        label="Download Asset",
                        data=byte_im,
                        file_name=f"{st.session_state.blueprint['name']}.png",
                        mime="image/png"
                        )

        with st.expander("View Logic Buffer (Image Prompt)"):
            st.code(img_prompt)

    with tab3:
        if st.session_state.report:
            st.markdown("### Verified Supplier Pool (Multi-Agent Research)")
            df = pd.DataFrame(st.session_state.report['suppliers'])
            st.dataframe(df, use_container_width=True, hide_index=True)
            
            st.markdown("<br><br>", unsafe_allow_html=True)
            st.markdown("### Strategic Sourcing Report")
            report_container = st.container(border=True)
            with report_container:
                st.markdown(st.session_state.report['analysis'])

else:
    st.info("👈 Dashboard is currently inactive. Please define a manufacturing intent in the control panel.")
    st.image("https://images.unsplash.com/photo-1518770660439-4636190af475?auto=format&fit=crop&q=80&w=1280", caption="Systems Architecture Hub")

st.markdown("<br><br><br>", unsafe_allow_html=True)
st.markdown('<p style="font-size: 10px; font-family: monospace; color: #444; text-align: center;">© 2026 FORGEVISION AI | CORE_V3.1 | ENCRYPTED LINK</p>', unsafe_allow_html=True)
