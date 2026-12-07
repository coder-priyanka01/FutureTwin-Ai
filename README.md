# 🔮 FutureTwin AI — Business Future Simulation Platform

<p align="center">
  <strong>Turning Business Data into Future Possibilities with Machine Learning</strong>
</p>

<p align="center">
  <a href="https://futuretwin-ai.streamlit.app/">
    <img src="https://img.shields.io/badge/Live%20Demo-Launch%20App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Live Demo"/>
  </a>
  <a href="https://github.com/coder-priyanka01/FutureTwin-Ai">
    <img src="https://img.shields.io/badge/GitHub-Source%20Code-181717?style=for-the-badge&logo=github" alt="GitHub"/>
  </a>
</p>

---

## 📌 Overview

**FutureTwin AI** is a machine-learning-powered business simulation platform designed to help users explore potential business outcomes through predictive analytics and interactive scenario modelling.

The platform combines multiple machine learning techniques to analyse business-related inputs, estimate revenue, predict future demand, segment customers, and analyse product-related text.

It also provides a **What-If Scenario Simulation** feature that allows users to explore how changes in business parameters, such as price and demand, may influence simulated revenue.

## 🎯 Problem Statement

Businesses often need to make decisions under uncertainty. Understanding potential changes in revenue, customer behaviour, and product demand can be challenging without analytical tools.

FutureTwin AI addresses this challenge by bringing predictive models and interactive scenario simulation together in one platform, helping users explore possible outcomes before making business decisions.

## ✨ Key Features

- **Revenue Prediction:** Estimates business revenue using a trained Random Forest Regressor.
- **Demand Prediction:** Classifies future demand using a Random Forest Classifier.
- **Customer Segmentation:** Groups customers into meaningful segments using K-Means clustering.
- **Product Text Analysis:** Processes product-related text using TF-IDF and Logistic Regression.
- **What-If Scenario Simulation:** Explores how changes in price and demand can affect simulated revenue.
- **Scenario Comparison:** Allows users to compare different hypothetical business outcomes.
- **Interactive Dashboard:** Provides an easy-to-use interface built with Streamlit.

## 🤖 Machine Learning Models

| Component | Technique | Purpose |
|---|---|---|
| Revenue Prediction | Random Forest Regressor | Estimate revenue |
| Demand Prediction | Random Forest Classifier | Predict demand category |
| Customer Segmentation | K-Means Clustering | Identify customer groups |
| Product Text Analysis | TF-IDF + Logistic Regression | Analyse product text |
| Scenario Simulation | Model predictions + What-If adjustments | Explore hypothetical outcomes |

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Frontend / Dashboard | Streamlit |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Text Processing | TF-IDF |
| Predictive Models | Random Forest, Logistic Regression |
| Clustering | K-Means |
| Data Visualization | Altair, Matplotlib |
| Model Persistence | Joblib / Pickle |

## ⚙️ How It Works

1. The application loads the trained machine learning models and their saved feature configurations.
2. Users provide business and product-related inputs through the Streamlit interface.
3. The platform processes the inputs and generates model-based predictions.
4. Users can explore hypothetical business changes through What-If Scenario Simulation.
5. Different scenario outcomes can be compared to understand how changes in assumptions may influence business performance.

## 📂 Project Structure

```text
FutureTwin-Ai/
│
├── .devcontainer/
├── .gitignore
├── README.md
├── Untitled.ipynb
├── app.py
├── requirements.txt
│
├── futuretwin_cluster_features.pkl
├── futuretwin_config.pkl
├── futuretwin_customer_scaler.pkl
├── futuretwin_demand_features.pkl
├── futuretwin_demand_model.pkl
├── futuretwin_kmeans.pkl
├── futuretwin_nlp_model.pkl
├── futuretwin_revenue_features.pkl
├── futuretwin_revenue_model.pkl
└── futuretwin_tfidf.pkl
```

## 🚀 Installation & Setup

Follow these steps to run FutureTwin AI locally.

**1. Clone the repository**

```bash
git clone https://github.com/coder-priyanka01/FutureTwin-Ai.git
```

**2. Navigate to the project directory**

```bash
cd FutureTwin-Ai
```

**3. Create a virtual environment (recommended)**

```bash
python -m venv venv
```

**4. Activate the virtual environment**

Windows:

```bash
venv\Scripts\activate
```

macOS / Linux:

```bash
source venv/bin/activate
```

**5. Install the required dependencies**

```bash
pip install -r requirements.txt
```

**6. Run the Streamlit application**

```bash
streamlit run app.py
```

The application will open in your default web browser.

## 💡 Use Cases

FutureTwin AI demonstrates how predictive analytics and machine learning can support business exploration in areas such as:

- Revenue estimation and planning
- Demand forecasting
- Customer behaviour analysis
- Product-related text analysis
- Business scenario comparison

## ⚠️ Important Note

FutureTwin AI is an exploratory decision-support project. Predictions and scenario simulations are estimates based on trained models and user-defined assumptions. They should not be treated as guaranteed business outcomes or financial advice.

## 🔮 Future Improvements

- Add more advanced forecasting techniques.
- Improve model evaluation and performance reporting.
- Include additional business metrics and scenario parameters.
- Enhance dashboard visualizations and reporting.
- Expand the range of business scenarios supported.

## 👩‍💻 Author

**Priyanka Kumari**

Aspiring Data Analyst | Python Developer | Machine Learning Enthusiast

- GitHub: [@coder-priyanka01](https://github.com/coder-priyanka01)
- Project: [FutureTwin AI](https://github.com/coder-priyanka01/FutureTwin-Ai)
- Live Demo: [Try FutureTwin AI](https://futuretwin-ai.streamlit.app/)

---

<p align="center">
  <strong>Built with Python, Machine Learning & a vision for smarter business decisions.</strong>
</p>
