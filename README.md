# Signal Three | Customer churn predictor

Streamlit demo for the Iranian Churn project. Open the app, choose a profile, edit any of the 12 inputs and press **Predict**. Frequent caller predicts stay (0/5 neighbors churned). Low usage predicts churn (5/5). Votes are not calibrated probabilities. Choose Custom to start with blank inputs. The app opens in dark mode and the top-right switch changes themes.

## Run locally

Use Python 3.11. From the repository root in Windows PowerShell run

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m streamlit run app.py
```

For an offline demo after installation, repeat only the last command. Open http://localhost:8501 in a browser.

On Streamlit Community Cloud select main, app.py and Python 3.11. The saved model is included. Only load trusted joblib files.

## Reproducibility

The optional export_model.py script rebuilds model.joblib from Customer Churn.csv. The app never trains. The pipeline drops raw age by input selection, encodes plan and status, applies log1p to SMS counts, scales nine numeric features and keeps three binary flags unscaled.

Week 3 used an unstratified 80/20 split with seed 42. Five shuffled stratified folds within the 2,520 training rows gave churn F1 0.782 ± 0.024. On 630 held-out rows, accuracy was 0.921, churn precision 0.794, recall 0.736 and F1 0.764. The classifier missed 29 of 110 churners.

AI assistance was used to package the team's Week 3 model, build the Streamlit interface and verify predictions.
