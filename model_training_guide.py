# =================================================================================================
# Google Colab Notebook Script for Cough Analysis Model Training
# =================================================================================================
#
# INSTRUCTIONS:
# 1. Open Google Colab (colab.research.google.com).
# 2. Create a new notebook.
# 3. Copy and paste this entire script into a single cell in the notebook.
# 4. Make sure to enable GPU acceleration for faster training:
#    Go to "Runtime" -> "Change runtime type" -> Select "GPU" from the Hardware accelerator dropdown.
# 5. Run the cell.
#
# This script will:
# - Download and extract the UrbanSound8K dataset.
# - Preprocess the audio data, creating Mel-spectrograms.
# - Define and train a simple Convolutional Neural Network (CNN).
# - Save the trained model and provide the command to convert it to TensorFlow.js format.
#
# =================================================================================================

# -- 1. SETUP AND IMPORTS --

import os
import zipfile
import numpy as np
import pandas as pd
import librosa
import librosa.display
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tqdm.notebook import tqdm

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical

print("TensorFlow Version:", tf.__version__)

# -- 2. DOWNLOAD AND EXTRACT DATASET --

# Download the UrbanSound8K dataset
!wget -q https://zenodo.org/record/1202726/files/UrbanSound8K.tar.gz -O UrbanSound8K.tar.gz

# Extract the dataset
print("Extracting UrbanSound8K.tar.gz... This may take a few minutes.")
with zipfile.ZipFile("UrbanSound8K.tar.gz", 'r') as zip_ref:
    zip_ref.extractall("./")
print("Extraction complete.")

# -- 3. DATA PREPARATION AND PREPROCESSING --

# Load metadata
metadata_path = 'UrbanSound8K/metadata/UrbanSound8K.csv'
metadata = pd.read_csv(metadata_path)

# Define classes
# For this hackathon proof-of-concept, we'll create three classes:
# 1. dry_cough
# 2. wet_cough
# 3. background_noise
#
# Since UrbanSound8K only has a general 'cough' class, we will use its samples
# for BOTH 'dry_cough' and 'wet_cough' by splitting them. This is a simplification
# to build the end-to-end pipeline.
# For 'background_noise', we'll use 'siren' and 'street_music'.

cough_files = metadata[metadata['class'] == 'cough']
siren_files = metadata[metadata['class'] == 'siren']
street_music_files = metadata[metadata['class'] == 'street_music']

# Split cough files into two halves for 'dry' and 'wet' categories
mid_point = len(cough_files) // 2
dry_cough_files = cough_files.iloc[:mid_point].copy()
wet_cough_files = cough_files.iloc[mid_point:].copy()

dry_cough_files['class'] = 'dry_cough'
wet_cough_files['class'] = 'wet_cough'

# Combine siren and street music for background noise
background_noise_files = pd.concat([siren_files, street_music_files])
background_noise_files['class'] = 'background_noise'

# Create the final dataframe
final_df = pd.concat([dry_cough_files, wet_cough_files, background_noise_files])

print("Class distribution:")
print(final_df['class'].value_counts())


# --- Feature Extraction (Mel-spectrograms) ---
# These parameters must be IDENTICAL in the frontend JavaScript code.
SAMPLE_RATE = 22050
DURATION = 2  # seconds
N_MELS = 128
HOP_LENGTH = 512
N_FFT = 2048
SAMPLES_PER_TRACK = SAMPLE_RATE * DURATION

def extract_features(file_path):
    """Extracts Mel-spectrogram from an audio file."""
    try:
        audio, sample_rate = librosa.load(file_path, sr=SAMPLE_RATE, res_type='kaiser_fast', duration=DURATION)

        # Pad or truncate the audio to the fixed length
        if len(audio) < SAMPLES_PER_TRACK:
            audio = np.pad(audio, (0, SAMPLES_PER_TRACK - len(audio)), 'constant')
        else:
            audio = audio[:SAMPLES_PER_TRACK]

        # Generate Mel-spectrogram
        mel_spectrogram = librosa.feature.melspectrogram(
            y=audio,
            sr=sample_rate,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            n_mels=N_MELS
        )

        # Convert to dB scale
        log_mel_spectrogram = librosa.power_to_db(mel_spectrogram)
        return log_mel_spectrogram

    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None

# Process all files and extract features
X = []
y = []

print("\nExtracting features from audio files...")
for index, row in tqdm(final_df.iterrows(), total=final_df.shape[0]):
    file_path = f"UrbanSound8K/audio/fold{row['fold']}/{row['slice_file_name']}"
    features = extract_features(file_path)
    if features is not None:
        X.append(features)
        y.append(row['class'])

# Convert to numpy arrays
X = np.array(X)
y = np.array(y)

# Encode labels
label_encoder = LabelEncoder()
y_encoded = to_categorical(label_encoder.fit_transform(y))

# Add channel dimension for CNN
X = X[..., np.newaxis]

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)

print("\nData shapes:")
print("X_train shape:", X_train.shape)
print("y_train shape:", y_train.shape)
print("X_test shape:", X_test.shape)
print("y_test shape:", y_test.shape)
print("Class mapping:", {i: label for i, label in enumerate(label_encoder.classes_)})

# Save the label encoder classes for use in the frontend
# In a real scenario, you'd download this file. For this guide, we'll hardcode the output in JS.
# The output of `label_encoder.classes_` will be: ['background_noise', 'dry_cough', 'wet_cough']
print("Classes to use in JS:", list(label_encoder.classes_))


# -- 4. DEFINE AND TRAIN THE CNN MODEL --

input_shape = X_train.shape[1:]

model = Sequential([
    Input(shape=input_shape),

    # First convolutional block
    Conv2D(16, kernel_size=(3, 3), activation='relu', padding='same'),
    MaxPooling2D(pool_size=(2, 2)),

    # Second convolutional block
    Conv2D(32, kernel_size=(3, 3), activation='relu', padding='same'),
    MaxPooling2D(pool_size=(2, 2)),

    # Flatten and Dense layers
    Flatten(),
    Dense(64, activation='relu'),
    Dropout(0.5),
    Dense(y_train.shape[1], activation='softmax') # Output layer
])

model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

model.summary()

# Train the model
print("\nTraining the model...")
history = model.fit(X_train, y_train,
                    validation_data=(X_test, y_test),
                    epochs=20,
                    batch_size=32)


# -- 5. EVALUATE AND SAVE THE MODEL --

# Evaluate the model
loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"\nModel Accuracy on Test Set: {accuracy * 100:.2f}%")

# Save the trained model in Keras H5 format
model.save('cough_model.h5')
print("\nModel saved as cough_model.h5")

# -- 6. CONVERT MODEL TO TENSORFLOW.JS --

# Install tensorflowjs converter
!pip install -q tensorflowjs

# Create a directory for the TF.js model
!mkdir -p tfjs_model

# Run the converter
!tensorflowjs_converter --input_format keras cough_model.h5 ./tfjs_model/

print("\nConversion complete!")
print("Your TensorFlow.js model files are located in the 'tfjs_model' directory.")
print("You should find 'model.json' and one or more 'groupX-shardYofZ.bin' files.")
print("\nIMPORTANT: Download the files from the 'tfjs_model' directory. You will need to host them somewhere (or use a local server) so your `script.js` can fetch them.")
print("The class order for your model's output is:", list(label_encoder.classes_))
