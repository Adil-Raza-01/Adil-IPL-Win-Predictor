# Adil's IPL Win Predictor 🏏

An interactive **IPL second-innings win-probability prediction** web application built with Python, Scikit-learn, and Streamlit.

The project began as a notebook-based model using three match-situation features. I later enhanced it into a player-aware prediction application and deployed it online.

## 🚀 Live Demo

**[Open Adil's IPL Win Predictor](https://adil-ipl-win-predictor.streamlit.app/)**

## 📈 Project Evolution

### Version 1 — Initial machine-learning model
The original notebook estimated the chasing team's win probability after 10 overs using three match-situation features:

- Runs required to reach the target
- Wickets in hand
- Runs scored in the last three overs

The initial project explored Logistic Regression and Decision Tree classification.

### Version 2 — Enhanced player-aware web application
I extended the project with additional historical player and venue information, then built an interactive Streamlit interface.

The enhanced application considers:

- Current score and target
- Wickets lost and runs scored in the last three overs
- Current striker and non-striker
- Selected key batters and their historical batting performance
- Selected key bowlers, historical bowling performance, and their remaining overs
- Venue-related historical chasing and first-innings scoring information

This enhancement makes the prediction input more detailed than the original three-feature model.

## 🧠 Machine Learning Approach

- **Model:** Logistic Regression
- **Preprocessing:** StandardScaler in a Scikit-learn pipeline
- **Data processing:** Python, Pandas, NumPy, and JSON
- **Historical data:** IPL match records from Cricsheet
- **Evaluation:** Hold-out test-set accuracy and ROC-AUC are calculated during model preparation

The app downloads the Cricsheet IPL JSON archive on first startup, builds historical player and venue features, and trains the model. The model is cached during the Streamlit session to avoid retraining on every interaction.

## 🛠️ Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Cricsheet IPL JSON data
- Git and GitHub

## ▶️ Run Locally

1. Clone this repository:
   ```bash
   git clone https://github.com/Adil-Raza-01/Adil-IPL-Win-Predictor.git
   ```
2. Open the project folder:
   ```bash
   cd Adil-IPL-Win-Predictor
   ```
3. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Start the Streamlit application:
   ```bash
   streamlit run app.py
   ```

An internet connection is required on first launch so the app can download the IPL dataset from Cricsheet.

## 📂 Repository Structure

```text
Adil-IPL-Win-Predictor/
├── app.py
├── requirements.txt
└── README.md
```

## 📚 Original Notebook Version

The original three-feature notebook project is available here:

[IPL Win Probability Prediction — Original GitHub Repository](https://github.com/Adil-Raza-01/IPL-Win-Probability-Prediction)

## ⚠️ Important Note

This application provides an estimated probability based on historical data and the information entered. It is an educational machine-learning project, not a guarantee of an actual match result. Player availability, match conditions, and other factors may affect real outcomes.

## 🙌 Acknowledgement

Historical cricket data is sourced from [Cricsheet](https://cricsheet.org/). Please refer to Cricsheet's website for dataset details and terms.

---

**Project by Adil Raza**  
**Live App:** https://adil-ipl-win-predictor.streamlit.app/  
**GitHub:** https://github.com/Adil-Raza-01/Adil-IPL-Win-Predictor
