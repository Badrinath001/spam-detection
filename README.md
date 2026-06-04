# 📩 Spam Detection ML App

## 🚀 Project Description
This is an end-to-end Machine Learning project that classifies messages as Spam or Not Spam using NLP and Machine Learning.

The model is deployed using FastAPI and Streamlit for user interaction.

---

## 🧠 Tech Stack
- Python
- Scikit-learn
- Pandas
- TF-IDF Vectorizer
- Multinomial Naive Bayes
- FastAPI (Backend API)
- Streamlit (Frontend UI)
- Joblib (Model saving)

---

## ⚙️ How it works
1. User enters a message in Streamlit UI
2. Streamlit sends request to FastAPI
3. FastAPI loads ML model (model.pkl)
4. Model predicts Spam or Not Spam
5. Result is shown on UI

---

## 🚀 Run Locally

### 1. Install dependencies
```bash
pip install -r requirements.txt
