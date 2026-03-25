import streamlit as st
import joblib
import numpy as np
import re
import nltk
nltk.download('stopwords', quiet=True)
from nltk.corpus import stopwords

# ══════════════════════════════════════════
# Load Models & Encoders
# ══════════════════════════════════════════
@st.cache_resource
def load_models():
    vectorizer    = joblib.load("models/tfidf_vectorizer.pkl")
    category_model = joblib.load("models/category_model.pkl")
    priority_model = joblib.load("models/priority_model.pkl")
    le_category   = joblib.load("models/le_category.pkl")
    le_priority   = joblib.load("models/le_priority.pkl")
    return vectorizer, category_model, priority_model, le_category, le_priority

vectorizer, category_model, priority_model, le_category, le_priority = load_models()

# ══════════════════════════════════════════
# Text Cleaning Function
# ══════════════════════════════════════════
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    tokens = text.split()
    tokens = [w for w in tokens if w not in stop_words]
    return ' '.join(tokens)

def predict_task(task_text):
    cleaned   = clean_text(task_text)
    vectorized = vectorizer.transform([cleaned])
    category  = le_category.inverse_transform(
                    category_model.predict(vectorized))[0]
    priority  = le_priority.inverse_transform(
                    priority_model.predict(vectorized))[0]
    return category, priority

# ══════════════════════════════════════════
# Page Config
# ══════════════════════════════════════════
st.set_page_config(
    page_title = "Smart Task Predictor",
    page_icon  = "🧠",
    layout     = "centered"
)

# ══════════════════════════════════════════
# Header
# ══════════════════════════════════════════
st.title("🧠 Smart Task Predictor")
st.markdown("#### AI powered task classifier and priority predictor")
st.markdown("---")

# ══════════════════════════════════════════
# Input Section
# ══════════════════════════════════════════
st.subheader("📝 Enter Your Task")
task_input = st.text_input(
    label       = "Type your task here",
    placeholder = "e.g. Finish assignment, Team meeting, Buy groceries"
)

predict_btn = st.button("🔍 Predict", use_container_width=True)

# ══════════════════════════════════════════
# Prediction Section
# ══════════════════════════════════════════
if predict_btn:
    if task_input.strip() == "":
        st.warning("Please enter a task first!")
    else:
        category, priority = predict_task(task_input)

        st.markdown("---")
        st.subheader("🎯 Prediction Results")

        col1, col2 = st.columns(2)

        # Category Result
        with col1:
            st.markdown("### 📂 Category")
            if category == "Work":
                st.success(f"💼  {category}")
            elif category == "Study":
                st.info(f"📚  {category}")
            elif category == "Personal":
                st.warning(f"🏠  {category}")

        # Priority Result
        with col2:
            st.markdown("### 🚨 Priority")
            if priority == "High":
                st.error(f"🔴  {priority}")
            elif priority == "Medium":
                st.warning(f"🟡  {priority}")
            elif priority == "Low":
                st.success(f"🟢  {priority}")

        # Summary box
        st.markdown("---")
        st.markdown("### 📋 Summary")
        st.markdown(f"""
        | Field    | Result       |
        |----------|--------------|
        | Task     | {task_input} |
        | Category | {category}   |
        | Priority | {priority}   |
        """)

# ══════════════════════════════════════════
# Batch Prediction Section
# ══════════════════════════════════════════
st.markdown("---")
st.subheader("📋 Try Multiple Tasks at Once")

sample_tasks = st.text_area(
    label       = "Enter multiple tasks (one per line)",
    placeholder = "Finish assignment\nTeam meeting\nBuy groceries\nCall friend",
    height      = 150
)

batch_btn = st.button("🔍 Predict All", use_container_width=True)

if batch_btn:
    if sample_tasks.strip() == "":
        st.warning("Please enter at least one task!")
    else:
        tasks = [t.strip() for t in sample_tasks.split('\n') if t.strip() != ""]
        st.markdown("### 📊 Batch Results")

        results = []
        for task in tasks:
            cat, pri = predict_task(task)
            results.append({
                "Task"    : task,
                "Category": cat,
                "Priority": pri
            })

        import pandas as pd
        results_df = pd.DataFrame(results)
        st.dataframe(results_df, use_container_width=True)

# ══════════════════════════════════════════
# Sidebar
# ══════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🧠 Smart Task Predictor")
    st.markdown("---")
    st.markdown("### About")
    st.markdown("""
    This app uses Machine Learning
    to classify your tasks and
    predict their priority level.
    """)
    st.markdown("---")
    st.markdown("### Categories")
    st.markdown("💼 **Work** — office tasks")
    st.markdown("📚 **Study** — learning tasks")
    st.markdown("🏠 **Personal** — daily life")
    st.markdown("---")
    st.markdown("### Priority Levels")
    st.markdown("🔴 **High** — urgent tasks")
    st.markdown("🟡 **Medium** — normal tasks")
    st.markdown("🟢 **Low** — not urgent")
    st.markdown("---")
    st.markdown("### Tech Stack")
    st.markdown("""
    - Python
    - Scikit-learn
    - NLTK
    - Streamlit
    - Pandas
    """)
    st.markdown("---")
    