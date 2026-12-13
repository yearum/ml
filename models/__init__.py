from models.id3 import buat_model_id3, latih_id3
from models.kmeans import buat_model_kmeans, latih_kmeans
from models.knn import buat_model_knn, latih_knn
from models.naive_bayes import buat_model_naive_bayes, latih_naive_bayes
from models.perceptron import (
    buat_dot_perceptron,
    buat_gambar_perceptron,
    buat_model_perceptron,
    latih_perceptron,
)
from models.regression import buat_model_regresi, latih_regresi
from models.svm import buat_model_svm, latih_svm

DAFTAR_MODEL = [
    "Regresi (Linear / Logistic Regression)",
    "KNN (K-Nearest Neighbors)",
    "Naive Bayes (Gaussian & Categorical)",
    "ID3 (Decision Tree - Entropy)",
    "K-Means (Clustering)",
    "SVM (Support Vector Machine)",
    "Perceptron (Neural Network Linear)",
]

__all__ = [
    "DAFTAR_MODEL",
    "buat_model_regresi",
    "latih_regresi",
    "buat_model_knn",
    "latih_knn",
    "buat_model_naive_bayes",
    "latih_naive_bayes",
    "buat_model_id3",
    "latih_id3",
    "buat_model_kmeans",
    "latih_kmeans",
    "buat_model_svm",
    "latih_svm",
    "buat_model_perceptron",
    "latih_perceptron",
    "buat_dot_perceptron",
    "buat_gambar_perceptron",
]
