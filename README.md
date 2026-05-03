# Airline Passenger Satisfaction — ML Analysis ✈️😊

An end-to-end machine learning analysis of airline passenger satisfaction. Covers 
data preparation, EDA, feature selection, Decision Tree classification, and K-Means 
clustering to uncover key drivers of passenger satisfaction.

---

## 🧩 Business Problem

> *"What factors influence airline passenger satisfaction, and how can airlines 
> improve the overall travel experience?"*

This project analyzes 103,904 passenger records to identify key satisfaction drivers 
and build predictive models to classify passengers as **satisfied** or 
**neutral/dissatisfied**.

---

## 📦 Dataset

- **Source:** [Kaggle — Airline Passenger Satisfaction](https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction)
- **Size:** 103,904 rows × 25 columns
- **Target variable:** `satisfaction` (binary: satisfied / neutral or dissatisfied)
- **Class distribution:**
  - Satisfied: 45,025 (43.3%)
  - Neutral or Dissatisfied: 58,879 (56.7%)

### Key Features
| Type | Attributes |
|------|-----------|
| Demographics | Gender, Age, Customer Type |
| Flight Info | Type of Travel, Class, Flight Distance |
| Service Ratings | Inflight wifi, Seat comfort, Food & drink, Online boarding, Entertainment |
| Delays | Departure Delay, Arrival Delay |

---

## 🔬 Methodology

### 1. Data Preparation
- **Missing values:** `Arrival Delay in Minutes` — imputed with column mean
- **Duplicates:** None found
- **Dropped columns:** `Unnamed: 0`, `id` (unnecessary)
- **Label Encoding:** Gender, Customer Type, Type of Travel, Class
- **Target Encoding:** `satisfied` → 1, `neutral or dissatisfied` → 0

### 2. EDA & Visualizations
- **Scatter plots** — Age, Flight Distance, Departure/Arrival Delay vs Satisfaction
- **Pair plots** — Service ratings, demographics, delays grouped by satisfaction
- **Correlation Heatmap** — Selected features vs satisfaction

### 3. Feature Selection (Univariate Filters)

**Gini Index — Top 5 Features:**
1. Flight Distance
2. Age
3. Departure/Arrival time convenient
4. Ease of Online booking
5. Inflight wifi service

**Chi-Square — Top 5 Features:**
1. Type of Travel
2. Flight Distance
3. Online boarding
4. Departure Delay in Minutes
5. Arrival Delay in Minutes

---

## 🤖 ML Techniques

### Technique 1 — Decision Tree Classifier

| Feature Selection | Accuracy | Precision | Recall | F1 Score |
|-------------------|:--------:|:---------:|:------:|:--------:|
| Chi-Square | 79.22% | 76.83% | 74.99% | 75.90% |
| **Gini Index** | **80.41%** | **77.85%** | **77.00%** | **77.42%** ✅ |

> **Finding:** Gini Index selected more impactful features, outperforming Chi-Square 
> across all metrics.

### Technique 2 — K-Means Clustering (k=3)
- Unsupervised clustering on Chi-Square selected features
- Visualized clusters across: Flight Distance, Type of Travel, Online Boarding, 
  Departure & Arrival Delays vs Satisfaction
- Revealed natural passenger segments with distinct satisfaction patterns

---

## 🏁 Conclusion

- **Gini Index** yields better feature sets than Chi-Square for this dataset
- **Online boarding, Type of Travel, and Flight Distance** are key satisfaction drivers
- Decision Tree with Gini-selected features achieves **80.41% accuracy**
- K-Means clustering reveals distinct passenger segments useful for targeted improvements

---

## 🛠️ Setup & Usage

### Prerequisites
- Python 3.8+
- Jupyter Notebook
- Kaggle API key (for dataset download)

### Install Dependencies
```bash
pip install kaggle pandas numpy matplotlib seaborn scikit-learn
```

### Run
```bash
jupyter notebook IDS_Airline.ipynb
```

---

## 📁 File Structure

```
Airline-Passenger-Satisfaction-ML-Analysis/
├── IDS_Airline.ipynb                        # Main notebook
└── README.md
```

---

## 📝 License

MIT License — for academic use.
