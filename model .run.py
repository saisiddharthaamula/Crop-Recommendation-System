# Importing necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, ConfusionMatrixDisplay
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
import joblib
import warnings
import os

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Step 1: Load the dataset
try:
    dataset_path = 'Crop_recommendation (1).csv'
    if not os.path.isfile(dataset_path):
        raise FileNotFoundError(f"{dataset_path} not found in the current directory.")
    df = pd.read_csv(dataset_path)
    print("Dataset loaded successfully.")
except FileNotFoundError as e:
    print(e)
    exit()

# Display the first few rows of the dataset
print("\nFirst 5 rows of the dataset:")
print(df.head())

# Step 2: Data Exploration
print("\nDataset Information:")
df.info()

print("\nChecking for missing values:")
print(df.isnull().sum())

print("\nStatistical Summary:")
print(df.describe())

# Step 3: Data Visualization
# Pairplot to visualize relationships (with sample size to avoid overload)
plt.figure(figsize=(10, 8))
sns.pairplot(df.sample(n=min(100, len(df))), hue='label')
plt.title("Pairplot of Features")
plt.show()

# Correlation Heatmap (excluding the non-numeric 'label' column)
plt.figure(figsize=(10, 6))
sns.heatmap(df.drop('label', axis=1).corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()

# Step 4: Data Preprocessing
# Splitting the data into features and target variable
X = df.drop(['label'], axis=1)
y = df['label']

# Splitting the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 5: Model Building and Evaluation using Pipelines
models = {
    "Random Forest": Pipeline([('scaler', StandardScaler()), ('model', RandomForestClassifier(random_state=42))]),
    "Decision Tree": Pipeline([('scaler', StandardScaler()), ('model', DecisionTreeClassifier(random_state=42))]),
    "Support Vector Machine": Pipeline([('scaler', StandardScaler()), ('model', SVC())]),
    "K-Nearest Neighbors": Pipeline([('scaler', StandardScaler()), ('model', KNeighborsClassifier())]),
    "Naive Bayes": Pipeline([('scaler', StandardScaler()), ('model', GaussianNB())])
}

# Function to train and evaluate models
def evaluate_models(models, X_train, y_train, X_test, y_test):
    results = {}
    for name, pipeline in models.items():
        # Train the model
        pipeline.fit(X_train, y_train)
        
        # Make predictions
        y_pred = pipeline.predict(X_test)
        
        # Evaluate the model
        accuracy = accuracy_score(y_test, y_pred)
        print(f"\nModel: {name}")
        print(f"Accuracy: {accuracy:.2f}")
        print("Classification Report:")
        print(classification_report(y_test, y_pred))
        
        # Display confusion matrix
        ConfusionMatrixDisplay.from_estimator(pipeline, X_test, y_test, display_labels=np.unique(y)).plot()
        plt.title(f"Confusion Matrix for {name}")
        plt.show()
        
        results[name] = accuracy
    return results

# Evaluate all models
model_performance = evaluate_models(models, X_train, y_train, X_test, y_test)

# Step 6: Select the best model based on accuracy
best_model_name = max(model_performance, key=model_performance.get)
best_pipeline = models[best_model_name]
print(f"\nBest Performing Model: {best_model_name} with Accuracy: {model_performance[best_model_name]:.2f}")

# Step 7: Hyperparameter Tuning for RandomForest (if it's the best model)
if best_model_name == "Random Forest":
    param_grid = {
        'model__n_estimators': [50, 100, 150],
        'model__max_depth': [None, 10, 20, 30],
        'model__min_samples_split': [2, 5, 10]
    }

    print("\nStarting Grid Search for RandomForest...")
    grid_search = GridSearchCV(best_pipeline, param_grid, cv=5, n_jobs=-1, verbose=1)
    grid_search.fit(X_train, y_train)

    # Best hyperparameters
    print("\nBest Hyperparameters for RandomForest:")
    print(grid_search.best_params_)

    # Evaluate the best model after tuning
    best_pipeline = grid_search.best_estimator_
    y_pred_best = best_pipeline.predict(X_test)
    print("\nFinal Model Evaluation (Optimized RandomForest):")
    print(f"Accuracy: {accuracy_score(y_test, y_pred_best):.2f}")
    print("Classification Report:")
    print(classification_report(y_test, y_pred_best))

    # Display confusion matrix for the best model
    ConfusionMatrixDisplay.from_estimator(best_pipeline, X_test, y_test, display_labels=np.unique(y)).plot()
    plt.title("Confusion Matrix for Optimized RandomForest")
    plt.show()

# Feature Importance (only for tree-based models)
if hasattr(best_pipeline.named_steps['model'], 'feature_importances_'):
    plt.figure(figsize=(10, 6))
    sns.barplot(x=X.columns, y=best_pipeline.named_steps['model'].feature_importances_)
    plt.title("Feature Importance for Best Model")
    plt.xticks(rotation=45)
    plt.show()

# Step 8: Saving the Best Model
save_path = r"C:\Users\abhin\OneDrive\Desktop\model\best_crop_recommendation_model.pkl"
os.makedirs(os.path.dirname(save_path), exist_ok=True)

try:
    joblib.dump(best_pipeline, save_path)
    print(f"\nBest model saved as 'best_crop_recommendation_model.pkl' in {save_path}")
except Exception as e:
    print(f"Error saving the model: {str(e)}")
