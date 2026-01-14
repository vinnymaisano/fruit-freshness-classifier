# Fruit Freshness Classifier

An automated end-to-end deep learning pipeline designed to classify the quality of fruit imagery. This project utilizes transfer learning with **MobileNetV2** to distinguish between fresh and rotten varieties across six categories with high precision.

## 🚀 Performance Summary
* **Accuracy:** 95.6%
* **Precision:** 96.7%
* **Recall:** 95.6%

## 🛠️ Technical Stack
* **Frameworks:** TensorFlow, Keras
* **Architecture:** MobileNetV2 (Transfer Learning)
* **Data Processing:** PIL (Pillow), Scikit-learn, split-folders
* **Visualization:** Matplotlib, Seaborn

## 📂 Project Structure
* `01_data_prep.ipynb`: Data cleaning, image validation, and stratified dataset splitting.
* `02_model_training.ipynb`: Model architecture definition, training, and evaluation.

## 🏗️ Methodology

### 1. Data Engineering & ETL
* **Sanitization:** Standardized diverse source imagery (PNG, WebP) into a uniform RGB JPEG format.
* **Validation:** Implemented integrity checks using `PIL.load()` to automatically prune corrupt or truncated files.
* **Dataset Partitioning:** Applied a stratified split to maintain class balance across Train (80%), Validation (10%), and Test (10%) sets.

### 2. Model Architecture
The model leverages **MobileNetV2** pre-trained on ImageNet as a feature extractor, topped with a custom classification head:
* **Base:** MobileNetV2 (Weights: ImageNet)
* **Head:** Global Average Pooling → Dense (128 units, ReLU) → Dropout (0.5) → Softmax Output (6 classes).
* **Optimization:** Adam optimizer with a learning rate of $1 \times 10^{-5}$.



### 3. Training Strategy
* **Data Augmentation:** Integrated real-time horizontal flips, rotations, zoom, and brightness adjustments to minimize overfitting.
* **Performance Optimization:** Utilized `tf.data.AUTOTUNE`, caching, and prefetching to maximize hardware efficiency.
* **Callbacks:** Employed `EarlyStopping` and `ReduceLROnPlateau` to ensure optimal convergence.

## 📊 Results
The model effectively classifies fruit into six distinct categories:
* `apple_fresh`, `apple_rotten`
* `banana_fresh`, `banana_rotten`
* `strawberry_fresh`, `strawberry_rotten`



## ⚙️ Installation & Usage
1. Clone the repository.
2. Install dependencies: 
   ```bash
   pip install tensorflow pillow scikit-learn matplotlib seaborn split-folders