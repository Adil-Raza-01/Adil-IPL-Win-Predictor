# IPL Win Probability Predictor

A Streamlit web application built from the model and prediction logic in the supplied Google Colab notebook.

## Run locally
1. Install Python 3.10 or newer.
2. Open a terminal in this folder.
3. Run `pip install -r requirements.txt`.
4. Run `streamlit run app.py`.

The first launch downloads the IPL JSON dataset from Cricsheet and prepares the model. This may take a few minutes.

## Deploy
Push these files to a GitHub repository, then create a Streamlit Community Cloud app pointing to `app.py`.

## Notes
- The app displays the prediction interface, not the Colab notebook.
- The original notebook model preparation and `calculate_prediction` logic are reused.
- Predictions are estimates, not guarantees.
