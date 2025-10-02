# lightweight_rockfall_detection.py

import rasterio
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib  # for saving the model


# --------------------------
# Step 1: Read DEM raster
# --------------------------
def read_dem(path):
    with rasterio.open(path) as src:
        dem = src.read(1)  # first band
        profile = src.profile
    return dem, profile


# --------------------------
# Step 2: Feature extraction
# --------------------------
def extract_features(dem):
    # Slope (gradient)
    dx, dy = np.gradient(dem)
    slope = np.sqrt(dx ** 2 + dy ** 2)

    # Roughness (local elevation variation)
    kernel_size = 3
    padded = np.pad(dem, xpad_width=kernel_size // 2, mode='edge')
    roughness = np.zeros_like(dem)
    for i in range(dem.shape[0]):
        for j in range(dem.shape[1]):
            local = padded[i:i + kernel_size, j:j + kernel_size]
            roughness[i, j] = np.max(local) - np.min(local)

    # Flatten features
    features = np.stack([dem, slope, roughness], axis=-1)
    features_flat = features.reshape(-1, 3)
    return features_flat


# --------------------------
# Step 3: Create labels (example)
# --------------------------
# 0 = safe, 1 = rockfall
# If you don’t have labels, you can simulate some for testing
def generate_labels(dem_flat):
    # Example: label high slope + high elevation areas as potential rockfall
    slope = dem_flat[:, 1]
    elevation = dem_flat[:, 0]
    labels = np.zeros_like(slope)
    labels[(slope > np.percentile(slope, 85)) & (elevation > np.percentile(elevation, 50))] = 1
    return labels


# --------------------------
# Step 4: Train model
# --------------------------
def train_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    clf = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    print("Classification Report:\n", classification_report(y_test, y_pred))
    return clf


# --------------------------
# Step 5: Predict rockfall risk map
# --------------------------
def predict_map(clf, features_flat, profile, output_path):
    pred_flat = clf.predict(features_flat)
    pred_map = pred_flat.reshape(profile['height'], profile['width'])

    # Save raster
    profile.update(dtype=rasterio.uint8, count=1)
    with rasterio.open(output_path, 'w', **profile) as dst:
        dst.write(pred_map.astype(rasterio.uint8), 1)
    print(f"Rockfall risk map saved to {output_path}")


# --------------------------
# Main function
# --------------------------
if __name__ == "__main__":
    dem_path = "dem.tif"  # your DEM file
    output_path = "rockfall_risk.tif"

    dem, profile = read_dem(dem_path)
    features_flat = extract_features(dem)
    labels = generate_labels(features_flat)

    clf = train_model(features_flat, labels)
    predict_map(clf, features_flat, profile, output_path)

    # Save model
    joblib.dump(clf, "rockfall_model.pkl")
