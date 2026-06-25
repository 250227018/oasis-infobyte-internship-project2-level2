# Wine Quality Prediction
# Oasis Infobyte Internship - Data Analytics Level 2, Project 2

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report


# Loading the wine quality dataset

df = pd.read_csv("C:/Users/hp/OneDrive/Desktop/datasets/WineQT.csv")

print("Shape:", df.shape)
df.head()



# Checking basic info
print(df.info())
print("\nMissing values:\n", df.isnull().sum())
print("\nQuality distribution:\n", df['quality'].value_counts())


plt.figure(figsize=(7, 4))
sns.countplot(x='quality', data=df, palette='Set2')
plt.title('Wine Quality Distribution')
plt.xlabel('Quality Score')
plt.ylabel('Count')
plt.tight_layout()
plt.savefig("quality_distribution.png")
plt.show()




plt.figure(figsize=(10, 7))
sns.heatmap(df.corr(), annot=True, fmt='.2f', cmap='coolwarm')
plt.title('Feature Correlation Heatmap')
plt.tight_layout()
plt.savefig("correlation_heatmap.png")
plt.show()




# Converting quality into binary: good (1) vs not good (0)
df['quality_label'] = df['quality'].apply(lambda x: 1 if x >= 6 else 0)

X = df.drop(['quality', 'quality_label'], axis=1)
y = df['quality_label']

print("Good wines:", y.sum(), "| Not good:", (y == 0).sum())




X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("Training samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])


rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)

print("Random Forest Accuracy:", round(accuracy_score(y_test, rf_pred) * 100, 2), "%")
print(classification_report(y_test, rf_pred))



sgd_model = SGDClassifier(max_iter=1000, random_state=42)
sgd_model.fit(X_train, y_train)
sgd_pred = sgd_model.predict(X_test)

print("SGD Classifier Accuracy:", round(accuracy_score(y_test, sgd_pred) * 100, 2), "%")
print(classification_report(y_test, sgd_pred))




svc_model = SVC(kernel='rbf', random_state=42)
svc_model.fit(X_train, y_train)
svc_pred = svc_model.predict(X_test)

print("SVC Accuracy:", round(accuracy_score(y_test, svc_pred) * 100, 2), "%")
print(classification_report(y_test, svc_pred))


models = ['Random Forest', 'SGD', 'SVC']
accuracies = [
    accuracy_score(y_test, rf_pred),
    accuracy_score(y_test, sgd_pred),
    accuracy_score(y_test, svc_pred)
]

plt.figure(figsize=(7, 4))
sns.barplot(x=models, y=accuracies, palette='muted')
plt.ylim(0.5, 1.0)
plt.title('Model Accuracy Comparison')
plt.ylabel('Accuracy')

for i, acc in enumerate(accuracies):
    plt.text(i, acc + 0.005, f"{acc*100:.1f}%", ha='center', fontsize=11)

plt.tight_layout()
plt.savefig("model_accuracy_comparison.png")
plt.show()




# Summary
print("=== Model Performance Summary ===")
for model_name, acc in zip(models, accuracies):
    print(f"{model_name}: {acc*100:.2f}%")

print("\nRandom Forest performed best due to ensemble learning.")
print("SVC also gave strong results with RBF kernel.")
print("SGD is faster but slightly less accurate on this dataset.")


