# Will this online shopper buy? - Purchase Prediction with Streamlit

**Student:** Ahmet Şahin - **Student number:** 0515220008
**Course:** Programming for Data Science - Term Project

**App link:** <https://yhkhjwz8p29drsne2evtyy.streamlit.app/>

## Project
An interactive Streamlit app that predicts whether an e-commerce browsing session ends with a purchase.
It walks through the full workflow in six tabs: data overview, visualization, pre-processing,
feature importance, a Random Forest classification model, and a prediction form.

## Dataset
**Online Shoppers Purchasing Intention Dataset** - Sakar, C. O. & Kastro, Y., UCI Machine Learning Repository (2018),
license CC BY 4.0.
<https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset>

- 12,330 rows; each row is one browsing session of a different user over one year.
- Target: `Revenue` (True = the session ended with a purchase, ~15% of the sessions).
- Predictors used: 10 numeric (page counts, durations, bounce/exit rates, page value, special day),
  `Month`, `VisitorType`, `Weekend`.
- File: `data/online_shoppers_intention.csv`

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## References
- Sakar, C. O., Polat, S. O., Katircioglu, M., & Kastro, Y. (2019). Real-time prediction of online shoppers'
  purchasing intention using multilayer perceptron and LSTM recurrent neural networks.
  *Neural Computing and Applications*, 31, 6893-6908.
- Streamlit documentation: <https://docs.streamlit.io>
- scikit-learn documentation (Pipeline, ColumnTransformer, OneHotEncoder, RandomForestClassifier):
  <https://scikit-learn.org/stable/>
- Course materials of Programming for Data Science.

## AI Use Statement
<!-- Bunu kendi cümlelerinle, dürüstçe düzenle. -->
I used Claude (Anthropic) as a helper while building this project: to understand the assignment requirements,
to draft the structure of `app.py` (Pipeline with OneHotEncoder and Random Forest, the six tabs) and this README.
I checked the output by running the app locally, reading every part of the code, comparing the numbers written in
the explanations with the actual data (e.g. correlations, medians, feature importances) and making sure the
encoder is fitted on the training set only.
