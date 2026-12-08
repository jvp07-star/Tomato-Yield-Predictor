# YieldVision — Tomato Crop Monitoring & Yield Estimation

YieldVision is an experimental computer-vision application for monitoring tomato crop photographs and viewing image-based yield estimates over time.

## Dashboard capabilities

- Upload and analyse multiple tomato group photographs in one monitoring session.
- Record a capture date and optional plot/batch label for each batch.
- View image-estimate history, daily averages, ranges and descriptive trend charts.
- Export monitoring observations as CSV.
- Look up a seven-day weather forecast for an Indian city or district.
- View temperature, rainfall probability, rainfall totals and wind alongside crop observations.

## Model pipeline

**EfficientNet-B0 → StandardScaler → Ridge Regression**

1. EfficientNet-B0 extracts a 1,280-dimensional visual feature vector from each uploaded group photograph.
2. The fitted StandardScaler transforms the feature vector.
3. The fitted Ridge Regression model estimates average recorded yield per plant.

The existing regression model is retained; the dashboard does not retrain it.

## Indian weather context

The dashboard retrieves location-level weather forecasts through the Open-Meteo API using the selected Indian city/district. Weather is shown as contextual monitoring information only.

**Important:** The current image model does not take weather variables as inputs. It does not adjust its yield estimate for Indian weather. A genuine weather-conditioned yield model would require aligned historical weather, crop-stage, location and measured harvest records across Indian growing seasons, followed by independent validation.

## Monitoring charts: interpretation

The timeline groups estimates by capture date. The daily mean, min/max range and simple descriptive direction are calculated from uploaded image estimates. These are monitoring indicators, not a validated harvest forecast or confidence interval. Use comparable camera angles, lighting and crop framing when capturing repeat photographs.

## Technology stack

| Component | Technology |
|---|---|
| Language | Python |
| Deep learning | PyTorch, Torchvision |
| Image feature extractor | EfficientNet-B0 |
| Regression | Scikit-learn Ridge |
| Web dashboard | Streamlit |
| Charts | Plotly |
| Data handling | Pandas, NumPy |
| Weather context | Open-Meteo API |
| Image processing | Pillow |

## Run locally

Clone the repository:

```bash
git clone https://github.com/jvp07-star/Tomato-Yield-Predictor.git
cd Tomato-Yield-Predictor
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the dashboard:

```bash
streamlit run app.py
```

## Preliminary evaluation and limitations

A preliminary four-group comparison previously produced MAE 18.09, RMSE 19.14 and R² 0.9927. This was a small group-level comparison and is not a confirmed independent generalisation score or a percentage accuracy claim.

The model was trained using group photographs and corresponding average recorded yield labels. It provides experimental group-photo-based estimates; it does not measure an individual plant's yield, count blossoms, or directly weigh fruit. The monitoring history is currently session-based; download the CSV to retain a copy between sessions.

## Future work

- Persist monitoring records in a database across user sessions.
- Collect more independent photographs and measured harvest outcomes.
- Train and validate a weather-conditioned model using Indian regional climate and crop-stage data.
- Incorporate blossom/fruit detection as a separate, validated module.
- Add farm-level sensor and irrigation data.

**Project status:** Experimental prototype.
