import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay

print("--- Step 1: Generating Dataset ---")
# Create a dummy classification dataset (simulating raw data)
X, y = make_classification(n_samples=1000, n_features=5, n_classes=2, random_state=42)
df = pd.DataFrame(X, columns=['Feature_1', 'Feature_2', 'Feature_3', 'Feature_4', 'Feature_5'])
df['Target'] = y
print("Dataset created successfully! Shape:", df.shape)

print("\n--- Step 2: Splitting Data (Train/Test) ---")
# Split the dataset: 80% for training the model and 20% for testing it
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)
print(f"Training shapes: {X_train.shape}, Testing shapes: {X_test.shape}")

print("\n--- Step 3: Training Random Forest Model ---")
# Initialize the Random Forest Classifier and fit it to the data
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
print("Model training completed successfully!")

print("\n--- Step 4: Making Predictions ---")
# Evaluate performance using the test partition
y_pred = model.predict(X_test)

print("\n--- Step 5: Generating Evaluation Metrics ---")
# Compute and print accuracy metrics via classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Generate and print the raw text matrix grid array layout 
cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix Array:\n", cm)

print("\n--- Step 6: Visualizing Confusion Matrix ---")
# Save a local image file plotting the performance layout visually
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Class 0', 'Class 1'])
disp.plot(cmap=plt.cm.Blues)
plt.title("Confusion Matrix Performance Layout")
plt.savefig("confusion_matrix_result.png")
print("Visual matrix saved locally as 'confusion_matrix_result.png'!")
