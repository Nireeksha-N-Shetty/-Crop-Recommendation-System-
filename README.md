# 🌱 Smart Crop Recommendation System

A machine learning application that recommends the **best crop to grow** based on soil nutrients and weather conditions.

**Live App:** Coming Soon | **Dataset:** [Crop Recommendation Dataset (Kaggle)](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset)

## Problem

Choosing the right crop is important for better agricultural productivity.

Different crops require different soil nutrients and environmental conditions. Farmers may find it difficult to identify which crop is most suitable for their land.

This project uses machine learning to recommend a suitable crop based on soil and weather information.

## Data

The project uses the Crop Recommendation dataset from Kaggle.

The dataset contains the following input features:

- Nitrogen (N)
- Phosphorus (P)
- Potassium (K)
- Temperature (°C)
- Humidity (%)
- Soil pH
- Rainfall (mm)

**Target column:** `label` (recommended crop name)

## What I did

1. Explored the dataset: checked data types, dataset shape, missing values and duplicate records.
2. Performed data analysis: crop distribution, statistical summary and feature correlation heatmap.
3. Cleaned the data: handled duplicate rows, missing values and unnecessary spaces in crop labels.
4. Encoded crop labels using Label Encoding.
5. Split the dataset into training and testing sets (80% training and 20% testing).
6. Trained and compared three machine learning models:
   - Random Forest
   - Decision Tree
   - Gaussian Naive Bayes
7. Evaluated model performance using accuracy score and classification report.
8. Saved the trained model for use in the Streamlit application.

## Charts

Add your actual chart images inside the `images` folder.

![Crop Distribution](images/crop_distribution.png)

![Feature Correlation Heatmap](images/correlation_heatmap.png)

![Model Accuracy Comparison](images/model_comparison.png)

## Results

Three machine learning algorithms were trained and compared.

| Model | Evaluation |
|---|---|
| Random Forest | Accuracy Score |
| Decision Tree | Accuracy Score |
| Gaussian Naive Bayes | Accuracy Score |

**Selected model:** Random Forest Classifier.

The Random Forest model is used in the Streamlit application to generate crop recommendations.

*Note: Add the actual accuracy percentages from your notebook output before publishing.*

## App

The project includes a Streamlit web application with a simple interface for farmers.

### Features

- Enter soil nutrient values (N, P, K).
- Enter soil pH.
- Enter temperature and humidity.
- Enter rainfall measurements.
- Get a recommended crop instantly.
- View prediction confidence as a percentage.
- Reset input values.

![Crop Recommendation App](images/app_screenshot.png)

## How to Run

**Step 1: Clone the repository**

```bash
git clone YOUR_GITHUB_REPOSITORY_LINK
```

**Step 2: Open the project folder**

```bash
cd Crop-Recommendation-System
```

**Step 3: Install the required libraries**

```bash
pip install -r requirements.txt
```

**Step 4: Run the Streamlit application**

```bash
python -m streamlit run app.py
```

The application will open in your browser.

## Files

- `Crop Recommendation Project.ipynb` – Complete machine learning code, data exploration, preprocessing, model training and evaluation.
- `app.py` – Streamlit web application.
- `crop_model.pkl` – Saved Random Forest model.
- `crop_scaler(1).pkl` – Saved scaler file.
- `data/` – Dataset (or dataset link).
- `images/` – Project charts and application screenshots.
- `requirements.txt` – Required Python libraries.

## Tools and Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib
- Streamlit
- Jupyter Notebook
- GitHub

## Future Improvements

- Add crop names in Kannada, Malayalam and Hindi.
- Provide fertilizer recommendations.
- Include crop-specific farming suggestions.
- Improve the application with additional agricultural information.

---

**Built by [Your Name]**

BCA, Dr. B. B. Hegde First Grade College, Kundapura.

During the AI/ML Project Training at MSDC, School of IT Skills, 2026.

🌾 *Technology for Smarter Agriculture!*
