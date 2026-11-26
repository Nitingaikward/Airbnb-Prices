# 🗽 NYC Airbnb Price Prediction Using Linear Regression

[![Python Version](https://img.shields.io/badge/Python-3.14%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.9.0-orange.svg?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.67.0-FF4B4B.svg?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Pandas](https://img.shields.io/badge/pandas-3.1.1-150458.svg?logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Academic Project](https://img.shields.io/badge/Status-Completed-success.svg)]()

> **An End-to-End Applied Machine Learning Capstone Project**  
> Predicting continuous fair-market nightly listing prices across New York City using classical Multiple Linear Regression with leakage-free preprocessing, 95th-percentile outlier trimming, Gauss-Markov residual diagnostics, and an interactive Streamlit web dashboard.

---

## 📑 Table of Contents
1. [Project Overview](#1-project-overview)
2. [Problem Statement](#2-problem-statement)
3. [Objectives](#3-objectives)
4. [Dataset Information & Kaggle Source](#4-dataset-information--kaggle-source)
5. [Technologies & Environment](#5-technologies--environment)
6. [Project Folder Structure](#6-project-folder-structure)
7. [Machine Learning Workflow](#7-machine-learning-workflow)
8. [Data Preprocessing Techniques](#8-data-preprocessing-techniques)
9. [Linear Regression Methodology](#9-linear-regression-methodology)
10. [Model Evaluation Metrics](#10-model-evaluation-metrics)
11. [Actual Project Results](#11-actual-project-results)
12. [Streamlit Application UI & Screenshots](#12-streamlit-application-ui--screenshots)
13. [Installation Instructions](#13-installation-instructions)
14. [How to Run the Jupyter Notebook](#14-how-to-run-the-jupyter-notebook)
15. [How to Run the Streamlit Application](#15-how-to-run-the-streamlit-application)
16. [Future Improvements](#16-future-improvements)
17. [Project Conclusion](#17-project-conclusion)

---

## 1. Project Overview
Short-term residential platforms like **Airbnb** have transformed urban hospitality by allowing residential property owners to list accommodations for traveling guests. New York City constitutes one of the most vibrant, competitive, and geographically heterogeneous short-term lodging markets globally.

Setting an accurate nightly rental rate is vital for market equilibrium:
- **Underpricing** deprives property hosts of legitimate rental revenue and depresses local neighborhood benchmarks.
- **Overpricing** leads to low booking velocity, prolonged calendar vacancy, and lost earnings.

This capstone project delivers a mathematically rigorous, fully reproducible Machine Learning pipeline utilizing **Multiple Linear Regression (Ordinary Least Squares)** to predict fair-market nightly listing rates ($/night) in New York City.

---

## 2. Problem Statement
Given historical tabular data describing New York City Airbnb properties—encompassing spatial coordinates, borough location, property space category, minimum stay constraints, availability, and historical guest reviews—can we develop an interpretable and statistically robust **Linear Regression** model to predict continuous nightly listing prices (`price` in USD)?

### Key Challenges:
- **Extreme Right Skewness**: Raw prices range from \$0 to \$10,000, creating severe high-leverage outliers.
- **Structural Missingness**: Listings with zero historical reviews exhibit structurally missing monthly review rates.
- **High Cardinality**: The micro-neighborhood column contains 221 distinct levels, threatening the Curse of Dimensionality.
- **Dummy Variable Trap**: Categorical encoding without dropped reference baselines introduces exact multicollinearity into the OLS design matrix.

---

## 3. Objectives
1. **Exploratory Data Analysis (EDA)**: Conduct comprehensive distributional, spatial, and correlation audits.
2. **Transparent Data Cleaning**: Impute structurally missing values based on domain logic without data fabrication.
3. **Outlier Mitigation**: Apply the **95th percentile rule** and lease-length thresholds to eliminate high-leverage points.
4. **Leakage-Free Feature Engineering**: Formulate a Scikit-Learn `ColumnTransformer` fitted strictly on training data.
5. **Model Estimation**: Train a Multiple Linear Regression model on an 80:20 split (`random_state=42`).
6. **Multi-Metric Evaluation**: Benchmark against baseline predictions using $R^2$, MAE, MSE, RMSE, and Median Absolute Error.
7. **Residual Diagnostics**: Evaluate Gauss-Markov assumptions and dissect error distributions across budget, economy, mid-range, and luxury price tiers.
8. **Interactive Deployment**: Deliver a production-grade Streamlit web application with real-time inference and value driver explanations.

---

## 4. Dataset Information & Kaggle Source
- **Dataset Name**: New York City Airbnb Open Data (2019)
- **Kaggle Source**: [New York City Airbnb Open Data on Kaggle](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data)
- **Local Location**: `dataset/raw/AB_NYC_2019.csv`
- **Raw Volume**: **48,895 records** across **16 features**

| Attribute | Data Type | Taxonomy | Description |
| :--- | :--- | :--- | :--- |
| `id` | Integer | Identifier | Unique listing identifier |
| `name` | String | Metadata | Public listing title |
| `host_id` | Integer | Identifier | Unique host identifier |
| `host_name` | String | Metadata | Registered host name |
| `neighbourhood_group` | Categorical | Nominal | NYC borough (Manhattan, Brooklyn, Queens, Bronx, Staten Island) |
| `neighbourhood` | Categorical | Nominal (High Card.) | Micro-neighborhood community (221 distinct levels) |
| `latitude` | Float | Continuous Numerical | Geographic latitude coordinate |
| `longitude` | Float | Continuous Numerical | Geographic longitude coordinate |
| `room_type` | Categorical | Nominal | Accommodation space (*Entire home/apt*, *Private room*, *Shared room*) |
| `price` | Float | Continuous Target | Nightly price in USD ($) |
| `minimum_nights` | Integer | Discrete Numerical | Minimum nights required per booking |
| `number_of_reviews` | Integer | Discrete Numerical | Total published guest reviews |
| `last_review` | Date / String | Temporal | Date of most recent review |
| `reviews_per_month` | Float | Continuous Numerical | Historical review velocity (reviews/month) |
| `calculated_host_listings_count` | Integer | Discrete Numerical | Total listings operated by the same host entity |
| `availability_365` | Integer | Discrete Numerical | Available calendar days in the upcoming 365 days |

---

## 5. Technologies & Environment
- **Programming Language**: Python 3.14.0 (Windows 64-bit launcher via `py`)
- **Data Manipulation**: Pandas `3.1.1`, NumPy `2.5.2`
- **Machine Learning**: Scikit-Learn `1.9.0`, SciPy `1.18.1`
- **Model Persistence**: Joblib `1.6.0`
- **Data Visualization**: Matplotlib `3.11.2`, Seaborn `0.13.2`
- **Interactive Web Dashboard**: Streamlit `1.67.0`
- **Research Notebook**: JupyterLab / Notebook `7.6.5`
- **Document & PDF Compilation**: ReportLab `4.4.1`, PyMuPDF `1.27.1`

---

## 6. Project Folder Structure
```text
Airbnb_Price_Prediction/
├── app/
│   └── streamlit_app.py                # Production Streamlit web application
├── dataset/
│   ├── raw/
│   │   ├── AB_NYC_2019.csv             # Raw Kaggle 2019 dataset (48,895 rows)
│   │   └── Airbnb_Dataset.zip          # Preserved source archive
│   ├── cleaned_airbnb.csv              # Cleaned dataset without nulls (48,884 rows)
│   └── processed_airbnb.csv            # Outlier-trimmed dataset (46,406 rows)
├── models/
│   └── linear_regression.pkl           # Serialized end-to-end Pipeline (preprocessor + OLS)
├── notebooks/
│   └── Airbnb_Price_Prediction.ipynb   # 22-section fully executed academic notebook
├── reports/
│   ├── dataset_verification.txt        # Initial dataset verification audit
│   ├── model_evaluation.txt            # Test set metric breakdown & baselines
│   ├── residual_analysis.txt           # Price tier error analysis breakdown
│   ├── eda_price_distribution.png      # Raw price distribution plot
│   ├── eda_room_type_distribution.png  # Room type count plot
│   ├── eda_neighbourhood_group_distribution.png # Borough distribution plot
│   ├── eda_correlation_heatmap.png     # Correlation matrix heatmap
│   ├── eda_missing_values.png          # Missing value bar plot
│   ├── outliers_before_treatment.png   # Boxplots/histograms before treatment
│   ├── outliers_after_treatment.png    # Boxplots/histograms after treatment
│   ├── model_evaluation.png            # Actual vs predicted and error benchmark
│   ├── residual_analysis.png           # Residual distributions and tier MAE
│   └── project_report.pdf              # Verified 1-page academic technical PDF
├── src/
│   ├── data_cleaning.py                # Data cleaning & imputation script
│   ├── outlier_treatment.py            # 95th percentile outlier filtering script
│   ├── preprocessing.py                # Reusable ColumnTransformer & pipeline builder
│   ├── train_model.py                  # Model training and artifact serialization script
│   └── predict.py                      # Batch CLI inference utility
├── requirements.txt                    # Python package dependencies
└── README.md                           # Comprehensive documentation
```

---

## 7. Machine Learning Workflow

```mermaid
flowchart TD
    A["Raw Dataset (AB_NYC_2019.csv)<br>48,895 rows × 16 columns"] --> B["Data Cleaning<br>• Impute reviews_per_month (0.0)<br>• Drop metadata & last_review<br>• Remove 11 zero-price listings"]
    B --> C["Cleaned Dataset<br>48,884 rows × 11 columns"]
    C --> D["Outlier Treatment<br>• Price > $355.00 (95th %ile)<br>• Minimum Nights ≥ 365"]
    D --> E["Processed Dataset<br>46,406 rows × 11 columns"]
    E --> F["Feature-Target Separation<br>X: 9 features | y: price"]
    F --> G["80:20 Train-Test Split<br>X_train: 37,124 | X_test: 9,282<br>random_state=42"]
    G --> H["ColumnTransformer Pipeline<br>• StandardScaler (7 numerical features)<br>• OneHotEncoder drop='first' (2 categorical)"]
    H --> I["Multiple Linear Regression (OLS)<br>Fitted exclusively on Training Data"]
    I --> J["Evaluation & Residual Diagnostics<br>• R², MAE, MSE, RMSE<br>• Tier Error Dissection ($10-$355)"]
    I --> K["Artifact Serialization<br>models/linear_regression.pkl"]
    K --> L["Interactive Streamlit Dashboard<br>app/streamlit_app.py"]
```

---

## 8. Data Preprocessing Techniques

### 1. Structural Missing Value Imputation
- `reviews_per_month` was missing across **10,052 records**.
- Cross-tabulation proved that **100.0%** of these missing instances occurred when `number_of_reviews == 0`.
- Because zero lifetime reviews structurally implies zero reviews per month, we imputed `0.0` rather than dropping 20.6% of the dataset.
- `last_review` was dropped to avoid arbitrary timestamp imputation and prevent temporal data leakage.

### 2. Outlier Identification & Treatment (95th Percentile Rule)
Linear regression is highly sensitive to extreme outliers because OLS minimizes **squared errors**, giving extreme luxury listings quadratic leverage over the hyper-plane.
- **Price Threshold**: The empirical 95th percentile was calculated at **\$355.00**. All 2,441 listings exceeding \$355.00 were removed.
- **Minimum Nights Threshold**: 43 listings requiring `minimum_nights >= 365` were removed as commercial long-term leases.
- **Total Trimmed**: 2,478 listings (5.07%), yielding **46,406 clean records**.

### 3. High-Cardinality Mitigation (The Curse of Dimensionality)
- The micro-neighborhood feature (`neighbourhood`) contained **221 distinct levels**.
- Encoding 221 levels would create 220 sparse binary columns, severely inflating the feature space relative to sample density and inducing matrix ill-conditioning.
- Continuous spatial coordinates (`latitude`, `longitude`) combined with macro-boroughs (`neighbourhood_group`) capture location without dimensionality explosion. `neighbourhood` was therefore omitted.

### 4. Categorical Encoding (The Dummy Variable Trap)
- Standard One-Hot Encoding with all $k$ levels introduces exact linear dependency ($\sum_{j=1}^k D_j = 1 = \mathbf{x}_{\text{intercept}}$), rendering the Gram matrix $(\mathbf{X}^T \mathbf{X})$ singular and non-invertible.
- Using `drop='first'`, `neighbourhood_group` (5 levels) was encoded into **4 binary columns** (Bronx baseline), and `room_type` (3 levels) into **2 binary columns** (Entire home/apt baseline).
- Combined with **7 standardized numerical predictors**, the design matrix comprises exactly **13 numerical columns**.

---

## 9. Linear Regression Methodology

The regression formulation estimates continuous price $\hat{y}$ as a linear combination of weighted features:
$$\hat{y} = \beta_0 + \sum_{j=1}^{p} \beta_j x_j$$

Weights are estimated using **Ordinary Least Squares (OLS)**:
$$\hat{\mathbf{\beta}} = (\mathbf{X}^T \mathbf{X})^{-1} \mathbf{X}^T \mathbf{y}$$

### Model Parameters & Learned Coefficients
- **Estimated Model Intercept ($\beta_0$)**: **\$157.49**

| Feature | Feature Type | Standardized Coefficient | Interpretation |
| :--- | :--- | :---: | :--- |
| `room_type_Shared room` | Categorical Dummy | **-$103.94** | Shared rooms discount price by ~$104 relative to entire homes |
| `neighbourhood_group_Staten Island`| Categorical Dummy | **-$83.55** | Staten Island exhibits lowest macro-geographic baseline |
| `room_type_Private room` | Categorical Dummy | **-$78.95** | Private rooms discount price by ~$79 relative to entire homes |
| `neighbourhood_group_Manhattan` | Categorical Dummy | **+$22.33** | Manhattan commands highest macro premium over Bronx baseline |
| `longitude` | Continuous Scaled | **-$13.52** | Eastern locations (outer boroughs) command lower rates |
| `neighbourhood_group_Brooklyn` | Categorical Dummy | **+$10.96** | High-demand borough premium over baseline |
| `availability_365` | Discrete Scaled | **+$9.17** | Commercial listings with year-round availability charge higher rates |
| `calculated_host_listings_count` | Discrete Scaled | **+$1.36** | Professional property managers price slightly higher |
| `minimum_nights` | Discrete Scaled | **+$1.11** | Minor upward premium for extended minimum stays |
| `neighbourhood_group_Queens` | Categorical Dummy | **+$0.57** | Modest baseline premium over Bronx |
| `number_of_reviews` | Discrete Scaled | **-$2.62** | Highly reviewed listings are often priced competitively |
| `reviews_per_month` | Continuous Scaled | **-$4.47** | High review velocity correlates with high-turnover budget rentals |
| `latitude` | Continuous Scaled | **-$5.69** | Higher latitude (northern uptown) yields slight negative trend |

---

## 10. Model Evaluation Metrics
Model performance was evaluated on the **9,282 held-out test instances** using four standard regression metrics:

1. **Coefficient of Determination ($R^2$)**:
   $$R^2 = 1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$$
   *Measures the proportion of target variance explained by the model.*
2. **Mean Absolute Error (MAE)**:
   $$\text{MAE} = \frac{1}{n} \sum_{i=1}^n |y_i - \hat{y}_i|$$
   *Measures the average absolute dollar magnitude of prediction errors.*
3. **Mean Squared Error (MSE)**:
   $$\text{MSE} = \frac{1}{n} \sum_{i=1}^n (y_i - \hat{y}_i)^2$$
   *Measures the average of the squared prediction errors, penalizing large discrepancies.*
4. **Root Mean Squared Error (RMSE)**:
   $$\text{RMSE} = \sqrt{\text{MSE}}$$
   *Standard deviation of the prediction residuals in original US dollar ($) units.*

---

## 11. Actual Project Results

### Held-Out Test Set Performance ($N = 9,282$)

| Metric | Model Test Score | Naive Baseline (Mean) | Academic Benchmark & Significance |
| :--- | :---: | :---: | :--- |
| **$R^2$ Score** | **0.4699** | 0.0000 | Explains **47.0%** of total test price variance |
| **Mean Absolute Error (MAE)** | **\$38.14** | \$57.40 | **33.5% error reduction** over baseline mean |
| **Mean Squared Error (MSE)** | **2,717.84** | 5,127.35 | **47.0% reduction** in variance of squared errors |
| **Root Mean Squared Error (RMSE)** | **\$52.13** | \$71.61 | **\$19.48 spread reduction** in standard error |
| **Median Absolute Error** | **\$28.34** | \$45.00 | **50% of all listings** are within \$28.34 of true price |

### Error Breakdown Across Price Tiers

| Price Bracket | Listings Count | Mean Actual Price | Mean Predicted Price | MAE ($) | Mean Residual | MAPE (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Budget (\$10 – \$75)** | 2,773 | \$52.92 | \$83.05 | \$30.65 | -\$30.12 | 57.9% |
| **Economy (\$75 – \$120)** | 2,427 | \$97.51 | \$116.89 | \$24.84 | -\$19.38 | 25.5% |
| **Mid-Range (\$120 – \$200)** | 2,467 | \$155.67 | \$150.93 | **\$28.69** | **+\$4.74** | **18.4%** |
| **Luxury (\$200 – \$355)** | 1,615 | \$260.65 | \$163.86 | \$97.05 | +\$96.79 | 37.2% |

> **Key Analytical Takeaway**: The model exhibits exceptional accuracy in the **Mid-Range segment (\$120–\$200)** with a Mean Residual of just **+\$4.74** and an 18.4% MAPE. Conversely, luxury listings (>\$200) are systematically underpredicted due to the absence of luxury physical attributes (designer finishes, skyline views, terraces).

---

## 12. Streamlit Application UI & Screenshots
The project includes a production web application built with **Streamlit** incorporating official Airbnb design aesthetics (Rausch Coral `#FF5A5F`, Babu Teal `#00A699`):

### Application Features:
- **🎛️ Interactive Parameter Controls**: Sliders and coordinate pickers for all 9 model features.
- **💡 1-Click Presets**: Pre-configured templates (*Midtown Manhattan High-Rise*, *Williamsburg Brooklyn Brownstone*, *Astoria Queens Private Room*).
- **💵 Multi-Duration Cards**: Instant estimation of nightly rates, 3-night weekend stays, and discounted 7-night trips.
- **🔍 Value Driver Breakdown**: Dynamic explanation of borough and room type premiums.
- **🗺️ Interactive Map Preview**: Real-time GPS coordinate plotting across NYC.
- **📈 Diagnostics Tab**: Direct visualization of model diagnostic curves and residual distributions.

```text
+----------------------------------------------------------------------------------------------------+
| 🏠 NYC Airbnb Price Predictor                                                                      |
| Predict fair market nightly rates across New York City using our trained ML Pipeline.              |
|                                                                                                    |
| +-------------------------+ +-------------------------+ +-------------------------+                |
| | ESTIMATED NIGHTLY PRICE | | ESTIMATED 3-NIGHT STAY  | | ESTIMATED 7-NIGHT STAY  |                |
| |       $194.53           | |        $583.59          | |       $1,293.62         |                |
| |      USD / night        | |   Ideal weekend trip    | |  Includes 5% discount   |                |
| +-------------------------+ +-------------------------+ +-------------------------+                |
|                                                                                                    |
| [🏷️ Price Estimation] [🗺️ Spatial Map Preview] [📈 Model Analytics] [📐 Methodology] [ℹ️ About]     |
+----------------------------------------------------------------------------------------------------+
```

---

## 13. Installation Instructions

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/NYC-Airbnb-Price-Prediction.git
cd NYC-Airbnb-Price-Prediction
```

### 2. Set Up a Virtual Environment (Recommended)
```bash
# Windows
py -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Required Dependencies
```bash
py -m pip install -r requirements.txt
```

---

## 14. How to Run the Jupyter Notebook
The fully documented 22-section research notebook covers the complete workflow from raw EDA to residual analysis.

```bash
py -m jupyter notebook notebooks/Airbnb_Price_Prediction.ipynb
```
Once opened, click **Kernel > Restart & Run All** to execute all cells from top to bottom.

---

## 15. How to Run the Streamlit Application
Launch the interactive dashboard locally:

```bash
py -m streamlit run app/streamlit_app.py
```

The application will launch in your browser at:
```text
Local URL:   http://localhost:8501
Network URL: http://<your-ip>:8501
```

---

## 16. Future Improvements
1. **Tree-Based Ensembles**: Implement **Random Forest**, **Gradient Boosting**, and **XGBoost/LightGBM** to capture complex non-linear splits and feature interactions.
2. **Log-Transform Target**: Apply a logarithmic target transformation $\log(\text{price})$ to stabilize variance and normalize right-skewness.
3. **Multimodal Data Integration**:
   - Extract unstructured listing descriptions using **Natural Language Processing (NLP)**.
   - Analyze property photographs using **Computer Vision** to quantify renovation and interior design quality.
4. **Hyper-Local Clustering**: Utilize K-Means spatial clustering or H3 geospatial hexagons to incorporate localized micro-neighborhood effects without high-cardinality inflation.

---

## 17. Project Conclusion
This project demonstrates that **Multiple Linear Regression (OLS)** provides an interpretable, transparent, and computationally efficient baseline for real estate pricing in New York City. 

By applying domain-justified missing value imputation, 95th-percentile outlier trimming, and categorical encoding with `drop_first=True`, the model achieved an **$R^2$ of 0.4699** and reduced prediction errors by **33.5%** over naive baselines. The accompanying **Streamlit application** and **one-page academic report** make the findings fully accessible for both academic evaluation and industry presentation.

---

## 👨‍💻 Author & Academic Project Info
- **Project**: NYC Airbnb Price Prediction Using Linear Regression
- **Course**: Applied Machine Learning & Data Science Capstone
- **Artifacts**: Serialized Pipeline (`models/linear_regression.pkl`), Research Notebook (`notebooks/`), Streamlit Web App (`app/`), Technical Report (`reports/project_report.pdf`)
- **License**: Distributed under the MIT License.
