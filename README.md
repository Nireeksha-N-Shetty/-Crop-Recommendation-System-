# -Crop-Recommendation-System-
Day 1-4 AI/ML Project

# Crop Recommendation System Using Machine Learning

## 1. About the Project
The Crop Recommendation System is a machine learning project that helps farmers identify the most suitable crop to grow based on soil nutrients and environmental conditions. It uses machine learning algorithms to predict the recommended crop from the given input values.

## 2. Features
- Predicts suitable crops based on soil and weather conditions.
- Takes N, P, K, temperature, humidity, pH, and rainfall as input.
- Uses machine learning models for crop prediction.
- Provides a simple and user-friendly interface.
- Compares the performance of different machine learning algorithms.

## 3. Dataset
The project uses the **Crop Recommendation Dataset** from Kaggle.

**Dataset Link:**  
https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset

The dataset contains the following input features:
- Nitrogen (N)
- Phosphorus (P)
- Potassium (K)
- Temperature
- Humidity
- pH Value
- Rainfall

**Target Variable:** Crop Label

## 4. Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit

## 5. Machine Learning Algorithms
The following algorithms are used in this project:

- **Random Forest Classifier:** Used to predict the suitable crop based on the input features.
- **Naive Bayes Classifier:** Used for crop classification based on the given data.

The models are evaluated using accuracy, precision, recall, and F1-score.

## 6. How to Run

**Step 1:** Clone the repository.

git clone YOUR_GITHUB_REPOSITORY_LINK


**Step 2:** Open the project folder.

cd Crop-Recommendation-System


**Step 3:** Install the required libraries.

pip install -r requirements.txt


**Step 4:** Run the application.

streamlit run app.py


## 7. Output / Screenshots
The application takes soil and weather details as input and displays the predicted crop.

Add screenshots of your application's interface and prediction results here.

## 8. Future Enhancements
- Add more machine learning algorithms.
- Improve prediction accuracy using additional data.
- Include real-time weather information.
- Support multiple languages for better accessibility.

## 9. Conclusion
This project demonstrates how machine learning can be used in agriculture to recommend suitable crops based on soil and environmental conditions. It provides a simple way to understand and apply machine learning to a real-world problem.
