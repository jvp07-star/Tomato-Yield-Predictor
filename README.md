# YieldVision- Tomato Yield Predictor

An experimental AI-powered tomato yield estimation application that uses computer vision and machine learning to analyse tomato plant group photographs.

Live Demo:
https://yieldvision.streamlit.app/

## Project Overview

This project explores the use of deep learning-based image feature extraction and machine learning regression to estimate the average recorded yield per plant from tomato group photographs.

The application allows users to upload a tomato plant photograph and receive an estimated average yield.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Deep Learning Framework | PyTorch |
| Image Feature Extraction | EfficientNet-B0 |
| Machine Learning | Scikit-learn |
| Regression Model | Ridge Regression |
| Web Application | Streamlit |
| Image Processing | Pillow |

## Model Workflow

1. User uploads a tomato plant group photograph.
2. EfficientNet-B0 extracts image features.
3. StandardScaler transforms the extracted features.
4. Ridge Regression generates a yield estimate.
5. The application displays the estimated average yield per plant.

## Model Architecture

**EfficientNet-B0 → StandardScaler → Ridge Regression**

The regression model uses 1,280 image features extracted from EfficientNet-B0.

## Running the Application Locally

Clone the repository:

```bash
git clone https://github.com/YOUR-USERNAME/tomato-yield-app.git
cd tomato-yield-app
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Launch the application:

```bash
streamlit run app.py
```

## Deployment

The application is designed for deployment using Streamlit Community Cloud.

1. Connect your GitHub account.
2. Select this repository.
3. Select `app.py` as the main file.
4. Deploy the application.

## Evaluation and Limitations

The model has undergone preliminary group-level comparisons using recorded yield data.

A four-group comparison produced:

- MAE: 18.09 recorded yield units
- RMSE: 19.14 recorded yield units
- R²: 0.9927

These are preliminary results from a small group-level evaluation, not a confirmed independent generalisation score. Further validation using independently collected photographs and yield measurements is required.

**Important:** This application provides experimental group-photo-based estimates. It does not measure the yield of an individual plant and should not be treated as a production-ready agricultural forecasting system.

## Future Improvements

- Expand the image dataset across growing conditions and cultivation cycles.
- Improve independent model validation.
- Integrate tomato blossom detection.
- Explore real-time yield estimation.
- Extend the application with multilingual reporting.

---

**Project:** Tomato Yield Prediction  
**Status:** Experimental Prototype
