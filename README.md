# -Crop-Recommendation-System-
Day 1-4 AI/ML Project

1. Project Overview

The Crop Recommendation System is a Machine Learning-based project that helps farmers identify the most suitable crop to grow based on soil nutrients and weather conditions.
The system takes input values such as Nitrogen (N), Phosphorus (P), Potassium (K), soil pH, temperature, humidity, and rainfall. It analyzes these values and recommends the most suitable crop using Machine Learning classification algorithms.
The main aim of this project is to support farmers in making better crop selection decisions and improving agricultural productivity.

2. Problem Statement

Farmers often face difficulties in selecting the right crop because crop growth depends on soil nutrients, soil pH, temperature, humidity, and rainfall.
Choosing an unsuitable crop may lead to poor crop growth and reduced production.
This project uses Machine Learning to analyze soil and weather conditions and recommend a suitable crop.

3. Objectives

To analyze soil nutrients and weather conditions.

To identify the relationship between soil characteristics and crops.

To build a Machine Learning model for crop prediction.

To compare Random Forest and Naive Bayes algorithms.

To develop a simple and user-friendly Streamlit application.

To help farmers make informed crop selection decisions.

4. Dataset

Dataset Name: Crop Recommendation Dataset
Source: Kaggle
Dataset Link: https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset

5. Machine Learning Approach

Type: Supervised Learning

Task: Multi-class Classification

Target Variable: Crop Label

Input Features:

Nitroge
Phosphorus
Potassium
Temperature
Humidity
Soil pH
Rainfall

Algorithms Used:

Random Forest Classifier

Gaussian Naive Bayes Classifier

Both algorithms are trained and evaluated to identify the better-performing model.

6. Technologies Used

Python

Pandas – Data handling and analysis

NumPy – Numerical operations

Scikit-learn – Machine Learning model training

Matplotlib and Seaborn – Data visualization

Joblib – Saving the trained model

Streamlit – Web application development

7. Project Workflow

Dataset Collection

Data Loading

Exploratory Data Analysis (EDA)

Data Preprocessing

Train-Test Split

Model Training

Model Evaluation

Model Comparison

Best Model Selection

Streamlit Application Development

8. Project Structure

Crop_Recommendation/
│
├── Crop_recommendation.csv
├── train_model.py
├── crop_model.pkl
├── app.py
├── requirements.txt
