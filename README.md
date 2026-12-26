# Scam SMS Detector

Classifies SMS messages as spam/scam or normal, with a Streamlit app that shows which words drove the verdict.

## Run
    pip install -r requirements.txt
    python train.py
    streamlit run app.py

## Data
SMS Spam Collection (UCI), tab-separated copy in `sms.tsv`. 5,169 messages after removing duplicates.

## Results
| Model | 5-fold CV F1 (training data) |
|---|---|
| Naive Bayes | 0.628 |
| Logistic Regression | 0.932 |
| Linear SVM (selected) | 0.946 |

Held-out test set (1,034 messages): accuracy 98.0%, spam precision 0.930, recall 0.908, F1 0.919.

## Limitations
The data is older English SMS, so newer scams (UPI, KYC, Hindi or Hinglish messages) may be missed.
