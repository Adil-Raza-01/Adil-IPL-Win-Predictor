# Adil's IPL Win Predictor

A Streamlit web app that uses the original player-aware IPL win-probability model from the Colab notebook. On first launch it downloads IPL JSON data from Cricsheet, recreates historical player and venue features, and trains the same Logistic Regression pipeline before accepting predictions.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

The first startup requires an internet connection to download the Cricsheet IPL dataset.
