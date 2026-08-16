"""
app.py
-------
Streamlit web application for the Spam Email Detection System.

Visual identity: a "mail security scanner" console — dark ink background,
teal/coral signal colors, monospace scan readout, and a circular confidence
gauge. Purely presentational layer; the underlying model logic is unchanged.

This app LOADS the previously trained model and TF-IDF vectorizer
(spam_model.pkl and vectorizer.pkl). It does NOT train the model itself.

Run 'python train_model.py' first, then launch this app with:
    streamlit run app.py
"""

import os
import time

import joblib
import streamlit as st

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "spam_model.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "vectorizer.pkl")
METRICS_PATH = os.path.join(BASE_DIR, "metrics.pkl")
CONFUSION_MATRIX_IMG = os.path.join(BASE_DIR, "confusion_matrix.png")

st.set_page_config(
    page_title="Spam Shield | Email Detection System",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

SAMPLE_SPAM = (
    "CONGRATULATIONS! You have WON a $1,000 Walmart gift card. "
    "Click here now to claim your free prize before it expires: bit.ly/claim-now. "
    "Text STOP to unsubscribe."
)
SAMPLE_HAM = (
    "Hey, just checking if we're still on for the project meeting tomorrow at 10am. "
    "Let me know if the conference room works or if we should move it."
)

SCAN_STEPS = [
    "Tokenizing message content...",
    "Removing stop words & normalizing text...",
    "Computing TF-IDF feature vector...",
    "Running Multinomial Naive Bayes classifier...",
    "Finalizing confidence score...",
]

# ---------------------------------------------------------------------------
# Theme (injected CSS)
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
    --bg: #0A0F1E;
    --bg-elevated: #101830;
    --card: #141D38;
    --border: #26315A;
    --text: #E8ECF7;
    --text-muted: #8C97BD;
    --accent-primary: #5B8CFF;
    --accent-safe: #22D3AE;
    --accent-spam: #FF5D73;
    --font-display: 'Space Grotesk', sans-serif;
    --font-body: 'Inter', sans-serif;
    --font-mono: 'JetBrains Mono', monospace;
}

.stApp {
    background:
        radial-gradient(circle at 15% 0%, rgba(91,140,255,0.10), transparent 45%),
        radial-gradient(circle at 85% 15%, rgba(34,211,174,0.08), transparent 40%),
        var(--bg);
    font-family: var(--font-body);
    color: var(--text);
}

section[data-testid="stSidebar"] {
    background: var(--bg-elevated);
    border-right: 1px solid var(--border);
}
section[data-testid="stSidebar"] * { color: var(--text) !important; }

h1, h2, h3, h4 { font-family: var(--font-display) !important; letter-spacing: -0.01em; }

/* ---------- Hero banner ---------- */
.hero {
    display: flex;
    align-items: center;
    gap: 18px;
    padding: 22px 28px;
    border-radius: 16px;
    background: linear-gradient(135deg, rgba(91,140,255,0.14), rgba(34,211,174,0.08));
    border: 1px solid var(--border);
    margin-bottom: 22px;
}
.hero-icon {
    font-size: 40px;
    line-height: 1;
    filter: drop-shadow(0 0 12px rgba(91,140,255,0.55));
}
.hero-title {
    font-family: var(--font-display);
    font-size: 28px;
    font-weight: 700;
    margin: 0;
    color: var(--text);
}
.hero-sub {
    font-family: var(--font-mono);
    font-size: 13px;
    color: var(--accent-safe);
    margin-top: 2px;
    letter-spacing: 0.03em;
}

/* ---------- Cards ---------- */
.panel {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 20px 22px;
    margin-bottom: 16px;
}
.panel-label {
    font-family: var(--font-mono);
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    color: var(--text-muted);
    margin-bottom: 6px;
}

/* ---------- Text area ---------- */
.stTextArea textarea {
    background: var(--bg-elevated) !important;
    color: var(--text) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    font-family: var(--font-mono) !important;
    font-size: 14px !important;
}
.stTextArea textarea:focus {
    border-color: var(--accent-primary) !important;
    box-shadow: 0 0 0 2px rgba(91,140,255,0.25) !important;
}

/* ---------- Buttons ---------- */
.stButton > button {
    font-family: var(--font-display) !important;
    font-weight: 600 !important;
    border-radius: 10px !important;
    border: 1px solid var(--accent-primary) !important;
    background: linear-gradient(135deg, #5B8CFF, #3E63D6) !important;
    color: #ffffff !important;
    padding: 0.55em 1.4em !important;
    transition: transform 0.12s ease, box-shadow 0.12s ease;
}
.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 6px 18px rgba(91,140,255,0.35);
}
.stButton > button[kind="secondary"] {
    background: var(--bg-elevated) !important;
    color: var(--text) !important;
    border: 1px solid var(--border) !important;
}

/* ---------- Result banners ---------- */
.result-spam, .result-safe {
    border-radius: 14px;
    padding: 18px 22px;
    font-family: var(--font-display);
    font-weight: 700;
    font-size: 20px;
    display: flex;
    align-items: center;
    gap: 12px;
    margin: 14px 0;
    animation: fadeIn 0.4s ease;
}
.result-spam {
    background: rgba(255,93,115,0.12);
    border: 1px solid var(--accent-spam);
    color: var(--accent-spam);
}
.result-safe {
    background: rgba(34,211,174,0.12);
    border: 1px solid var(--accent-safe);
    color: var(--accent-safe);
}
@keyframes fadeIn { from { opacity: 0; transform: translateY(4px); } to { opacity: 1; transform: translateY(0); } }

/* ---------- Scan console ---------- */
.console {
    background: #060A16;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px 18px;
    font-family: var(--font-mono);
    font-size: 12.5px;
    color: var(--accent-safe);
    line-height: 1.9;
}
.console .done { color: var(--text-muted); }
.console .cursor { color: var(--accent-primary); animation: blink 1s step-start infinite; }
@keyframes blink { 50% { opacity: 0; } }

/* ---------- Metric cards ---------- */
.metric-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 6px; }
.metric-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px;
    text-align: center;
}
.metric-value { font-family: var(--font-display); font-size: 26px; font-weight: 700; color: var(--accent-primary); }
.metric-label { font-family: var(--font-mono); font-size: 11px; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.08em; margin-top: 4px; }

/* ---------- Gauge ---------- */
.gauge-wrap { display: flex; align-items: center; gap: 22px; }
.gauge {
    width: 118px; height: 118px; border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    position: relative;
}
.gauge-inner {
    width: 92px; height: 92px; border-radius: 50%;
    background: var(--card);
    display: flex; flex-direction: column; align-items: center; justify-content: center;
}
.gauge-value { font-family: var(--font-display); font-size: 20px; font-weight: 700; color: var(--text); }
.gauge-caption { font-family: var(--font-mono); font-size: 9px; color: var(--text-muted); text-transform: uppercase; }

/* Sample buttons text wrap */
.stButton > button p { white-space: normal !important; }

/* Tabs */
.stTabs [data-baseweb="tab-list"] { gap: 6px; }
.stTabs [data-baseweb="tab"] {
    font-family: var(--font-display);
    font-weight: 600;
    background: var(--bg-elevated);
    border-radius: 10px 10px 0 0;
    padding: 10px 18px;
    color: var(--text-muted);
}
.stTabs [aria-selected="true"] { color: var(--accent-primary) !important; }

.footer-note {
    font-family: var(--font-mono);
    font-size: 11px;
    color: var(--text-muted);
    text-align: center;
    margin-top: 20px;
    letter-spacing: 0.03em;
}
</style>
"""


# ---------------------------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model_and_vectorizer():
    """Load the trained model and TF-IDF vectorizer from disk."""
    if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTORIZER_PATH):
        return None, None
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    return model, vectorizer


@st.cache_resource
def load_metrics():
    """Load saved evaluation metrics, if available."""
    if not os.path.exists(METRICS_PATH):
        return None
    return joblib.load(METRICS_PATH)


def predict_email(text: str, model, vectorizer):
    """Transform input text and return prediction + confidence score."""
    text_clean = text.lower().strip()
    features = vectorizer.transform([text_clean])
    prediction = model.predict(features)[0]
    probabilities = model.predict_proba(features)[0]  # [P(ham), P(spam)]
    confidence = probabilities[prediction]
    return prediction, confidence, probabilities


# ---------------------------------------------------------------------------
# UI helper renderers
# ---------------------------------------------------------------------------
def render_gauge(confidence: float, is_spam: bool) -> str:
    """Build a CSS conic-gradient circular confidence gauge."""
    pct = round(confidence * 100)
    color = "var(--accent-spam)" if is_spam else "var(--accent-safe)"
    return f"""
    <div class="gauge-wrap">
        <div class="gauge" style="background: conic-gradient({color} {pct}%, #1D2748 {pct}% 100%);">
            <div class="gauge-inner">
                <div class="gauge-value">{pct}%</div>
                <div class="gauge-caption">confidence</div>
            </div>
        </div>
        <div>
            <div class="panel-label" style="margin-bottom:8px;">Model Confidence</div>
            <div style="color: var(--text-muted); font-size: 13.5px; max-width: 320px;">
                This score reflects the model's estimated probability, not a
                guarantee. Always use judgment for high-stakes messages.
            </div>
        </div>
    </div>
    """


def run_scan_animation(placeholder):
    """Render a small animated 'scanning' console for interactivity."""
    lines = []
    for i, step in enumerate(SCAN_STEPS):
        lines.append(f'<span class="done">✓ {step}</span>')
        cursor = '<span class="cursor">▍</span>' if i == len(SCAN_STEPS) - 1 else ""
        placeholder.markdown(
            f'<div class="console">{"<br>".join(lines)}{cursor}</div>',
            unsafe_allow_html=True,
        )
        time.sleep(0.22)


# ---------------------------------------------------------------------------
# Main application
# ---------------------------------------------------------------------------
def main():
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    if "email_input" not in st.session_state:
        st.session_state["email_input"] = ""
    if "history" not in st.session_state:
        st.session_state["history"] = []

    model, vectorizer = load_model_and_vectorizer()
    metrics = load_metrics()

    # ------------------------------------------------------------------
    # Sidebar
    # ------------------------------------------------------------------
    with st.sidebar:
        st.markdown("### 🛰️ Spam Shield")
        st.caption("Email/SMS Spam Detection · College Mini Project")
        st.markdown("---")

        st.markdown("**⚙️ Pipeline**")
        st.markdown(
            "- TF-IDF Vectorization\n"
            "- Multinomial Naive Bayes\n"
            "- Trained on 5,169 labeled messages"
        )

        if metrics is not None:
            st.markdown("---")
            st.markdown("**📈 Quick Stats**")
            st.markdown(
                f"Accuracy: `{metrics['accuracy']*100:.1f}%`  \n"
                f"F1-score: `{metrics['f1_score']*100:.1f}%`"
            )

        st.markdown("---")
        st.markdown("**🧪 Try a sample message**")
        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("🚨 Spam example", use_container_width=True):
                st.session_state["email_input"] = SAMPLE_SPAM
        with col_b:
            if st.button("✅ Ham example", use_container_width=True):
                st.session_state["email_input"] = SAMPLE_HAM

        if st.session_state["history"]:
            st.markdown("---")
            st.markdown("**🕓 Recent Scans**")
            for item in reversed(st.session_state["history"][-5:]):
                icon = "🚨" if item["label"] == "Spam" else "✅"
                st.caption(f"{icon} {item['label']} · {item['confidence']:.0f}% — {item['snippet']}")

    # ------------------------------------------------------------------
    # Hero header
    # ------------------------------------------------------------------
    st.markdown(
        """
        <div class="hero">
            <div class="hero-icon">🛰️</div>
            <div>
                <p class="hero-title">Spam Email Detection System</p>
                <p class="hero-sub">MODEL: TF-IDF + MULTINOMIAL NAIVE BAYES &nbsp;|&nbsp; STATUS: READY</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if model is None or vectorizer is None:
        st.error(
            "Model files not found. Please train the model first by running:\n\n"
            "`python train_model.py`\n\n"
            "This will generate 'spam_model.pkl' and 'vectorizer.pkl' in the "
            "project folder."
        )
        return

    tab_predict, tab_dashboard = st.tabs(["🔍  Analyze Email", "📊  Model Dashboard"])

    # -----------------------------------------------------------------
    # Tab 1: Email analysis
    # -----------------------------------------------------------------
    with tab_predict:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown('<div class="panel-label">Message Content</div>', unsafe_allow_html=True)
        st.write("Enter the content of an email below to determine whether it is spam or legitimate.")

        email_text = st.text_area(
            "Email content",
            height=200,
            placeholder="Paste the email or message content here...",
            key="email_input",
            label_visibility="collapsed",
        )

        analyze_clicked = st.button("⚡ Analyze Email", type="primary")
        st.markdown("</div>", unsafe_allow_html=True)

        if analyze_clicked:
            if not email_text or not email_text.strip():
                st.warning("⚠️ Please enter some email text before analyzing.")
            else:
                console_placeholder = st.empty()
                run_scan_animation(console_placeholder)

                prediction, confidence, probabilities = predict_email(
                    email_text, model, vectorizer
                )
                console_placeholder.empty()

                is_spam = prediction == 1
                label = "Spam" if is_spam else "Ham"

                if is_spam:
                    st.markdown(
                        '<div class="result-spam">🚨 Spam Email Detected</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        '<div class="result-safe">✅ Not Spam / Legitimate Email</div>',
                        unsafe_allow_html=True,
                    )

                st.markdown('<div class="panel">', unsafe_allow_html=True)
                st.markdown(render_gauge(confidence, is_spam), unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)

                with st.expander("See full probability breakdown"):
                    c1, c2 = st.columns(2)
                    c1.metric("P(Ham)", f"{probabilities[0]*100:.2f}%")
                    c2.metric("P(Spam)", f"{probabilities[1]*100:.2f}%")
                    st.progress(float(probabilities[1]))

                # Log to session history for the sidebar
                st.session_state["history"].append(
                    {
                        "label": label,
                        "confidence": confidence * 100,
                        "snippet": email_text.strip()[:40] + ("..." if len(email_text.strip()) > 40 else ""),
                    }
                )

    # -----------------------------------------------------------------
    # Tab 2: Dashboard
    # -----------------------------------------------------------------
    with tab_dashboard:
        if metrics is None:
            st.info(
                "No saved metrics found. Metrics are generated automatically "
                "when you run 'python train_model.py'."
            )
        else:
            st.markdown('<div class="panel-label">Model Performance Overview</div>', unsafe_allow_html=True)
            st.markdown(
                f"""
                <div class="metric-grid">
                    <div class="metric-card"><div class="metric-value">{metrics['accuracy']*100:.1f}%</div><div class="metric-label">Accuracy</div></div>
                    <div class="metric-card"><div class="metric-value">{metrics['precision']*100:.1f}%</div><div class="metric-label">Precision</div></div>
                    <div class="metric-card"><div class="metric-value">{metrics['recall']*100:.1f}%</div><div class="metric-label">Recall</div></div>
                    <div class="metric-card"><div class="metric-value">{metrics['f1_score']*100:.1f}%</div><div class="metric-label">F1-Score</div></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.caption(
                f"Evaluated on {metrics['test_size']} test samples "
                f"(trained on {metrics['train_size']} samples)."
            )

            col_left, col_right = st.columns([1, 1])
            with col_left:
                st.markdown('<div class="panel">', unsafe_allow_html=True)
                st.markdown('<div class="panel-label">Classification Report</div>', unsafe_allow_html=True)
                st.code(metrics["classification_report"])
                st.markdown("</div>", unsafe_allow_html=True)

            with col_right:
                st.markdown('<div class="panel">', unsafe_allow_html=True)
                st.markdown('<div class="panel-label">Confusion Matrix</div>', unsafe_allow_html=True)
                if os.path.exists(CONFUSION_MATRIX_IMG):
                    st.image(CONFUSION_MATRIX_IMG, use_container_width=True)
                else:
                    st.write(metrics["confusion_matrix"])
                st.markdown("</div>", unsafe_allow_html=True)

    st.markdown(
        '<div class="footer-note">College Mini Project · Spam Email Detection using TF-IDF + Multinomial Naive Bayes</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
