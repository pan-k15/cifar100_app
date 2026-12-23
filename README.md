# CIFAR-100 Class (100 classes) Classifier — Streamlit app

Upload one or more images, choose which trained models to run, and see the predictions in a table.

## Features
- Upload **one or many images** (PNG, JPG, WEBP, BMP).
- **Pick any models** from the sidebar: deep learning (MLP, Simple CNN, ResNet-18, EfficientNet-B0), classical ML (Naive Bayes, k-NN, Logistic Regression, Linear/RBF SVM, Random Forest) and the hybrid model. Models are listed with their test accuracy. You can filter them by family.
- **Results tab:** one row per image × model, with a thumbnail, prediction, confidence bar and top-k list. The Superclass column shows which of the 20 superclasses the predicted class belongs to. You can download the table as a CSV.
- **Compare models tab:** one row per image and one column per model, plus a majority vote and an agreement score. It also shows how fast each model is per image.
- **Images tab:** a gallery with each model's prediction. You can also show the 32×32 version each model actually sees.

## Setup
1. Run `CIFAR100_ML_vs_DL_Classification.ipynb` (on Kaggle or locally). It saves every model to `outputs_fine/models/`.
2. Copy the **contents** of that folder into `models/` here. Copy all of it: `feature_extractors.joblib` is needed by the classical models and `manifest.csv` supplies the names and accuracies.
3. Install and run:
   ```bash
   pip install -r requirements.txt
   streamlit run app.py
   ```
   You can also leave the models where they are and type the folder path into the sidebar.

## Notes
- **scikit-learn version:** `.joblib` models only load reliably with the scikit-learn version they were trained with. Check it in the notebook (`import sklearn; sklearn.__version__`) and install the same one, e.g. `pip install scikit-learn==1.x.y`. The PyTorch `.pt` models don't have this problem.
- **Image size:** every image is center-cropped to a square and shrunk to 32×32, like CIFAR. Photos where one object fills the frame work best. You can turn off cropping in the sidebar.
- **SVM confidence:** SVMs don't output probabilities, so their confidence is blank and their top-k list is ranked by decision score.
- **Hybrid model:** the first run downloads the ImageNet EfficientNet-B0 weights (~20 MB), so it needs internet once.
- This app checks that each model was trained on the 100-class labels and refuses models from the other notebook.
- A GPU is used automatically if available; CPU is fine for a handful of images.
