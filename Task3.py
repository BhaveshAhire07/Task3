import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import os

# Define file path
file_path = 'D:\\Bhavesh goldi\\Python file\\bank-full.csv'

# Check if file exists
if not os.path.exists(file_path):
    print(f"Error: The file {file_path} does not exist. Please download 'bank-full.csv' from "
          f"https://archive.ics.uci.edu/dataset/222/bank+marketing (extract from bank.zip) and save it to {file_path}")
else:
    # Load the dataset
    df = pd.read_csv(file_path, sep=';')
    print(f"Dataset loaded successfully. Shape: {df.shape} (rows, columns)")

    # Data Cleaning and Preparation
    print("\nInitial Data Info:")
    print(df.info())

    print("\nMissing Values:")
    print(df.isnull().sum())

    # Encode categorical variables
    df = pd.get_dummies(df, columns=['job', 'marital', 'education', 'default', 'housing', 'loan', 'contact', 'month', 'poutcome', 'y'])
    df['y_yes'] = df['y_yes'].astype(int)

    # Features and target
    X = df.drop(columns=['y_yes', 'y_no'])
    y = df['y_yes']

    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Build and train the decision tree classifier
    dt_classifier = DecisionTreeClassifier(random_state=42, max_depth=4)
    dt_classifier.fit(X_train, y_train)

    # Predictions
    y_pred = dt_classifier.predict(X_test)

    # Evaluate the model
    accuracy = accuracy_score(y_test, y_pred)
    conf_matrix = confusion_matrix(y_test, y_pred)

    print(f"\nModel Accuracy: {accuracy:.2f}")

    # Visualize confusion matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', xticklabels=['No', 'Yes'], yticklabels=['No', 'Yes'])
    plt.title('Confusion Matrix for Decision Tree Classifier')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.show()
    plt.savefig('confusion_matrix.png')

    # Visualize the decision tree
    plt.figure(figsize=(25, 15))
    plot_tree(dt_classifier, feature_names=X.columns, class_names=['No', 'Yes'], filled=True, rounded=True, impurity=True, fontsize=10, max_depth=4)
    plt.title('Decision Tree for Customer Purchase Prediction')
    plt.show()
    plt.savefig('decision_tree.png')

    # Feature importance (updated to fix FutureWarning)
    feature_importance = pd.DataFrame({'feature': X.columns, 'importance': dt_classifier.feature_importances_})
    feature_importance = feature_importance.sort_values('importance', ascending=False).head(10)
    plt.figure(figsize=(10, 6))
    sns.barplot(x='importance', y='feature', hue=feature_importance['feature'], data=feature_importance, palette='viridis', legend=False)
    plt.title('Top 10 Feature Importances in Decision Tree')
    plt.xlabel('Importance')
    plt.ylabel('Feature')
    plt.show()
    plt.savefig('feature_importance.png')

    # Ensure all plots are closed
    plt.close('all')