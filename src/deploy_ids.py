from fhe_utils import create_context, encrypt_vector, decrypt_vector
import os
import joblib
import numpy as np
import pandas as pd
import time
import tenseal as ts

# --------------------------------------------------
# 1. Load Model & Feature Names
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(BASE_DIR, "models", "final_ids_model.pkl")
FEATURE_PATH = os.path.join(BASE_DIR, "models", "feature_names.pkl")

model = joblib.load(MODEL_PATH)
feature_names = joblib.load(FEATURE_PATH)

print("✅ Model and feature names loaded successfully!")

# --------------------------------------------------
# 2. Initialize Homomorphic Encryption
# --------------------------------------------------

context = create_context()
print("🔐 Homomorphic encryption context initialized!")

# --------------------------------------------------
# 3. Encrypted Storage Path
# --------------------------------------------------

ENCRYPTED_STORAGE_PATH = os.path.join(BASE_DIR, "results", "encrypted_traffic.bin")

# --------------------------------------------------
# 4. Prediction Function
# --------------------------------------------------

def predict_traffic(sample_input):
    """
    Predict network traffic class with encryption pipeline
    """

    # Start timing
    start_time = time.time()

    # Convert input to DataFrame
    df_input = pd.DataFrame([sample_input], columns=feature_names)

    # Convert to vector
    feature_vector = df_input.values.tolist()[0]

    # -----------------------------
    # Encrypt Traffic Data
    # -----------------------------
    encrypted_vector = encrypt_vector(context, feature_vector)
    print("🔒 Traffic data encrypted")

    # -----------------------------
    # Store encrypted traffic
    # -----------------------------
    with open(ENCRYPTED_STORAGE_PATH, "wb") as f:
        f.write(encrypted_vector.serialize())

    print("💾 Encrypted traffic stored securely")

    # -----------------------------
    # Load encrypted traffic
    # -----------------------------
    with open(ENCRYPTED_STORAGE_PATH, "rb") as f:
        encrypted_loaded = ts.ckks_vector_from(context, f.read())

    print("📂 Encrypted traffic loaded")

    # -----------------------------
    # Decrypt traffic
    # -----------------------------
    decrypted_vector = decrypt_vector(encrypted_loaded)
    print("🔓 Traffic data decrypted")

    # Convert back to DataFrame
    df_decrypted = pd.DataFrame([decrypted_vector], columns=feature_names)

    # Model prediction
    prediction = model.predict(df_decrypted)[0]
    probabilities = model.predict_proba(df_decrypted)
    confidence = np.max(probabilities)

    # End timing
    end_time = time.time()
    execution_time = end_time - start_time

    print(f"⏱ Encrypted pipeline time: {execution_time:.6f} seconds")

    return prediction, confidence


# --------------------------------------------------
# 5. Simulated IDS System (Batch Processing)
# --------------------------------------------------

if __name__ == "__main__":

    REAL_SAMPLE_PATH = os.path.join(BASE_DIR, "models", "real_test_sample.pkl")

    real_sample, true_label = joblib.load(REAL_SAMPLE_PATH)

    # Simulate multiple traffic samples
    traffic_batch = [real_sample for _ in range(5)]
    true_labels = [true_label for _ in range(5)]

    print("\n🚀 Processing Batch Traffic...\n")

    for i, sample in enumerate(traffic_batch):

        print(f"\n📡 Traffic Sample {i+1}")

        label, confidence = predict_traffic(sample)

        print(f"🎯 True Label: {true_labels[i]}")
        print(f"🔍 Predicted Class: {label}")
        print(f"📊 Confidence Score: {confidence:.4f}")

        if label != "BENIGN":
            print("🚨 ALERT: Potential Attack Detected!")
        else:
            print("✅ Traffic is normal.")