# Term Deposit Predictor (Streamlit)

## Run locally (Python 3.12 or later)

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Create a GitHub repository and push the **contents** of this folder (include `.streamlit/`).
2. Sign in at https://share.streamlit.io and create a new app from that repository.
3. Set the main file to `app.py` and choose Python 3.12 or later in the advanced settings.
4. Deploy.

The app and its data may be visible to anyone with the link. The dataset has no names, but
check your sharing settings before uploading real customer files.

## Files

| Path | Purpose |
|---|---|
| `app.py` | The web app: single prediction, batch scoring, insights |
| `features.py` | Preprocessing shared by training and prediction |
| `train.py` | Rebuilds the model (`python train.py`) |
| `models/best_model.joblib` | Trained model and call threshold |
| `data/` | Training data and a sample upload file |

## Using a different model

The app expects `models/best_model.joblib` to hold `{"pipeline": ..., "threshold": ...}`, where the
pipeline accepts the raw columns (without `duration`). A model with different preprocessing needs
matching changes in `app.py`. The reliability figures in the Insights tab are also specific to this model.
