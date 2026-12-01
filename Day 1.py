#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os


# In[2]:


df=pd.read_csv("C:\\Users\\Dell\\Downloads\\archive\\Crop_recommendation.csv")


# In[3]:


print(df)


# In[4]:


df.head()


# In[5]:


df.shape


# df.info()

# In[6]:


df.describe()


# In[7]:


df.isnull().sum()


# In[8]:


plt.figure(figsize=(12,6))

sns.boxplot(data=df, x="rainfall", y="label")

plt.title("Rainfall vs Crop Label")
plt.xlabel("Rainfall Rate")
plt.ylabel("Crop Name")

plt.show()


# In[10]:


plt.figure(figsize=(10,7))

sns.heatmap(df.select_dtypes(include="number").corr(),
            annot=True,
            cmap="coolwarm",
            linewidths=0.5)

plt.title("Correlation Heatmap")

plt.show()


# In[11]:


plt.figure(figsize=(14,6))

sns.countplot(data=df, x="label")

plt.title("Count of Different Crops")
plt.xlabel("Crop Name")
plt.ylabel("Count")

plt.xticks(rotation=90)

plt.show()


# In[12]:


df.hist(figsize=(12,10), bins=20)

plt.suptitle("Histogram of Crop Dataset")

plt.tight_layout()

plt.show()


# In[13]:


plt.figure(figsize=(12,6))

sns.boxplot(data=df, x="label", y="N")

plt.title("Nitrogen vs Crop Label")
plt.xticks(rotation=90)

plt.show()


# In[ ]:


#Traning the models


# In[ ]:





# In[1]:


# Crop Recommendation System

# Step 1: Import libraries
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import make_pipeline

import joblib



# In[3]:


# Step 2: Load dataset
data = pd.read_csv("C:\\Users\\Dell\\Downloads\\archive\\Crop_recommendation.csv")

print("Dataset Loaded Successfully")
print(data.head())



# In[4]:


# Step 3: Separate features and target
X = data.drop("label", axis=1)
y = data["label"]



# In[6]:


# Step 4: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


# In[14]:


# Step 5: Create models
models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=100, random_state=42
    ),
    "Naive Bayes": make_pipeline(
        StandardScaler(),
        GaussianNB()
    )

   
}



# In[ ]:





# In[15]:


# Step 6: Train and compare models
best_model = None
best_accuracy = 0

for name, model in models.items():

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    print("\n", name)
    print("Accuracy:", accuracy * 100, "%")

    print(classification_report(y_test, y_pred))

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = model



# In[16]:


# Step 7: Save best model
joblib.dump(best_model, "crop_model.pkl")

print("\nBest Model Saved Successfully!")
print("Best Accuracy:", best_accuracy * 100, "%")


# In[ ]:





# In[ ]:




