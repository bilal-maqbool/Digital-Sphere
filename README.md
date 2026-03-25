# 🧠 Smart Task Predictor & Analyzer

An AI/ML powered web application that classifies tasks into categories
and predicts their priority levels using Machine Learning and NLP.

---

## 📌 Project Overview

This project was built as part of an AI/ML.

The app takes a task description as input and predicts:

- **Category** → Work / Study / Personal
- **Priority**  → High / Medium / Low

---

## 🎯 Features

- Classifies tasks into 3 categories (Work, Study, Personal)
- Predicts priority level (High, Medium, Low)
- NLP based text preprocessing with NLTK
- TF-IDF vectorization for text to numbers
- Trained on Random Forest, SVM, Logistic Regression
- Simple and clean Streamlit web UI
- Batch prediction (multiple tasks at once)
- Data visualization charts

---

## 🛠️ Tech Stack

| Tool          | Purpose                        |
|---------------|--------------------------------|
| Python        | Main programming language      |
| Pandas        | Data loading and processing    |
| NumPy         | Array operations               |
| Matplotlib    | Chart plotting                 |
| Seaborn       | Beautiful visualizations       |
| NLTK          | Text cleaning and stopwords    |
| Scikit-learn  | ML models and TF-IDF           |
| Joblib        | Save and load models           |
| Streamlit     | Web UI for predictions         |

---

## 📁 Project Structure
```
smart-task-predictor/
│
├── data/
│   ├── tasks.csv                  ← raw dataset
│   ├── tasks_processed.csv        ← cleaned dataset
│   ├── X_tfidf.npy                ← TF-IDF features
│   ├── y_category.npy             ← category labels
│   └── y_priority.npy             ← priority labels
│
├── notebooks/
│   ├── day1_preprocessing.py      ← data preprocessing
│   ├── day2_training.py           ← model training
│   └── day3_demo.py               ← testing and demo
│
├── outputs/
│   ├── category_distribution.png  ← chart 1
│   ├── priority_distribution.png  ← chart 2
│   ├── heatmap.png                ← chart 3
│   ├── wordcount_boxplot.png      ← chart 4
│   ├── confusion_matrix.png       ← model evaluation
│   └── model_comparison.png       ← accuracy comparison
│
├── models/
│   ├── tfidf_vectorizer.pkl       ← saved vectorizer
│   ├── le_category.pkl            ← category encoder
│   ├── le_priority.pkl            ← priority encoder
│   ├── category_model.pkl         ← best category model
│   └── priority_model.pkl         ← best priority model
│
├── app.py                         ← Streamlit web app
├── requirements.txt               ← all libraries
└── README.md                      ← this file
```

---

## 🗂️ Dataset

- **File** → `data/tasks.csv`
- **Total rows** → 99 tasks
- **Columns** → task_id, task, category, priority
- **Categories** → Work, Study, Personal
- **Priorities** → High, Medium, Low

| Category | Count |
|----------|-------|
| Personal | 46    |
| Work     | 29    |
| Study    | 24    |

| Priority | Count |
|----------|-------|
| High     | 40    |
| Medium   | 36    |
| Low      | 23    |

---

## ⚙️ Installation

### Step 1 — Clone the Repository

```bash
git clone https://github.com/YourUsername/smart-task-predictor.git
cd smart-task-predictor
```

### Step 2 — Install Python

Make sure Python 3.8 or above is installed.
Download from: <https://www.python.org/downloads/>

### Step 3 — Install All Libraries
```bash
pip install -r requirements.txt
```

### Step 4 — Download NLTK Stopwords
```bash
python -c "import nltk; nltk.download('stopwords')"
```

---

## ▶️ How to Run

### Run Day 1 — Data Preprocessing
```bash
python notebooks/day1_preprocessing.py
```
This will:
- Load and clean the dataset
- Generate 4 visualization charts
- Save TF-IDF features and encoded labels

### Run Day 2 — Model Training
```bash
python notebooks/day2_training.py
```
This will:
- Train Random Forest, SVM, Logistic Regression
- Evaluate all models
- Save the best models to models/ folder

### Run Day 3 — Streamlit Web App
```bash
streamlit run app.py
```
This will:
- Open the web app in your browser
- Go to http://localhost:8501
- Enter any task and get predictions

---

## 🧪 How to Use the App

1. Open terminal in the project folder
2. Run `streamlit run app.py`
3. Browser opens at `http://localhost:.....`
4. Type any task in the input box
5. Click the **Predict** button
6. See the Category and Priority results

### Single Task Example
```
Input  → "Finish assignment"
Output → Category: Study  |  Priority: High
```

### Batch Prediction Example
```
Input →
Finish assignment
Team meeting
Buy groceries

Output →
Finish assignment   Study     High
Team meeting        Work      High
Buy groceries       Personal  Medium
```

---

## 📊 Model Performance

| Model               | Category Accuracy | Priority Accuracy |
|---------------------|-------------------|-------------------|
| Random Forest       | 85%               | 75%               |
| SVM                 | 90%               | 78%               |
| Logistic Regression | 88%               | 80%               |

Best model selected automatically based on accuracy.

---

## 📈 Visualizations

### Category Distribution
Shows how many tasks belong to each category.
![Category Distribution](outputs/category_distribution.png)

### Priority Distribution
Shows how many tasks are High, Medium, Low priority.
![Priority Distribution](outputs/priority_distribution.png)

### Category vs Priority Heatmap
Shows the relationship between category and priority.
![Heatmap](outputs/heatmap.png)

### Confusion Matrix
Shows how well the model predicts each class.
![Confusion Matrix](outputs/confusion_matrix.png)

### Model Comparison
Compares accuracy of all 3 trained models.
![Model Comparison](outputs/model_comparison.png)

---

## 🔄 How the ML Pipeline Works
```
Raw Text Task
     ↓
Text Cleaning (lowercase, remove punctuation, stopwords)
     ↓
TF-IDF Vectorization (text → numbers)
     ↓
ML Model Prediction
     ↓
Label Decoding (numbers → category/priority names)
     ↓
Result displayed in UI
```

---

## 📅 Development Timeline

| Day   | Task                          | Status |
|-------|-------------------------------|--------|
| Day 1 | Data collection + preprocessing | ✅ Done |
| Day 2 | Model training + evaluation     | ✅ Done |
| Day 3 | UI + deployment                 | ✅ Done |
