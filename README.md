# COVID-19 Indonesia Case Forecasting — Milestone 3

**Student:** Angal Hemanth Reddy (A00088732)  
**Module:** CMP-L016 Deep Learning Applications  
**Project:** #27 — COVID-19 Case Forecasting Using Deep Learning Ensembles  
**University:** University of Roehampton London

## 🌐 Live Demo

**Web App:** [https://huggingface.co/spaces/angalhemanthreddy/covid19-indonesia-forecast](https://huggingface.co/spaces/angalhemanthreddy/covid19-indonesia-forecast)

---

## 📁 Repository Structure

```
.
├── Hemanth_Milestone3.ipynb       # Notebook: GRU training, testing, analysis (run in Colab)
├── app.py                         # Flask web application (deployment)
├── train_model.py                 # Model training script (generates artifacts)
├── requirements.txt               # Python dependencies
├── README.md                      # This file
├── Milestone3_Report.docx         # IEEE-style written report
├── Milestone3_Presentation.pptx   # Project presentation slides
└── covid_19_indonesia_time_series_all.csv  # Raw dataset (Kaggle)
```

---

## 📊 Project Overview

This project builds a deep learning model to forecast daily new COVID-19 cases in Indonesia 7 days ahead. Using the publicly available COVID-19 Indonesia Time Series dataset from Kaggle (31,822 rows, March 2020 – September 2022), the pipeline filters to the national aggregate, applies 7-day smoothing to remove weekly reporting artefacts, and engineers 22 features across four groups: calendar, lag, rolling statistics, and epidemiological rates. A two-layer stacked GRU (128 → 64 units) with BatchNorm, Dropout, and Huber loss is trained on 85% of the chronological history and evaluated on a strictly held-out 15% new-data block, with performance compared against naïve persistence baselines. The trained model is deployed as an interactive web application on Hugging Face Spaces.

---

## 🚀 How to Run Locally

```bash
# 1. Clone the repository
git clone https://github.com/angalhemanthreddy/covid19-indonesia-forecast.git
cd covid19-indonesia-forecast

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train the model (generates artifacts)
python train_model.py

# 4. Start the web application
python app.py

# 5. Open http://localhost:5000 in your browser
```

---

## 📊 Sample Results

| Origin Date | Target Date | Predicted | Actual | % Error |
|---|---|---|---|---|
| 2022-07-15 | 2022-07-22 | 5,228 | 4,606 | 13.5% |
| 2022-08-01 | 2022-08-08 | 5,859 | 5,516 | 6.2% |
| 2022-06-10 | 2022-06-17 | 3,751 | 897 | 318.1% |

---

## 📚 Data Source

Hendratno, *COVID-19 Indonesia Time Series — All*, Kaggle.  
https://www.kaggle.com/datasets/hendratno/covid19-indonesia

## 🛠️ Built With

TensorFlow/Keras · scikit-learn · Flask · Streamlit · pandas · NumPy · Matplotlib · Seaborn
