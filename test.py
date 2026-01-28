import pickle

# Load trained model
with open('iris_logistic_regression.pkl', 'rb') as file:
    model = pickle.load(file)

# Load feature names
with open('feature_names.pkl', 'rb') as file:
    feature_names = pickle.load(file)

# Load target names
with open('target_names.pkl', 'rb') as file:
    target_names = pickle.load(file)

print("✅ Model and metadata loaded successfully")
print("Feature names:", feature_names)
print("Target names:", target_names)

# Test samples (you can modify these)
test_samples = [
    [5.1, 3.5, 1.4, 0.2],   # Setosa
    [6.0, 2.9, 4.5, 1.5],   # Versicolor
    [6.9, 3.1, 5.4, 2.1]    # Virginica
]

# Make predictions
predictions = model.predict(test_samples)

print("\n🔍 Test Predictions:")
for sample, pred in zip(test_samples, predictions):
    print(f"Input: {sample} → Predicted Species: {target_names[pred]}")