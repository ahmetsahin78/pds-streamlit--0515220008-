import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

st.set_page_config(page_title="Online Shopper Purchase Prediction", layout="wide")

DATA_URL = "https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset"
TARGET = "Revenue"
NUM_COLS = ["Administrative", "Administrative_Duration", "Informational", "Informational_Duration",
            "ProductRelated", "ProductRelated_Duration", "BounceRates", "ExitRates",
            "PageValues", "SpecialDay"]
CAT_COLS = ["Month", "VisitorType"]
BOOL_COLS = ["Weekend"]
# Anonymous integer codes (OS, browser, region, traffic source) carry no meaning a user could enter.
DROPPED = ["OperatingSystems", "Browser", "Region", "TrafficType"]
FEATURES = NUM_COLS + CAT_COLS + BOOL_COLS


@st.cache_data
def load_data():
    return pd.read_csv("data/online_shoppers_intention.csv")


@st.cache_resource
def train_model(df):
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    # The encoder is inside the Pipeline, so it learns the categories from the training set only.
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
    ], remainder="passthrough", verbose_feature_names_out=False)
    model = Pipeline([
        ("pre", pre),
        ("rf", RandomForestClassifier(n_estimators=200, random_state=42)),
    ])
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    return model, X_train, X_test, y_train, y_test, y_pred


raw = load_data()
df = raw.drop_duplicates().reset_index(drop=True)
model, X_train, X_test, y_train, y_test, y_pred = train_model(df)
acc = accuracy_score(y_test, y_pred)

with st.sidebar:
    st.header("Model performance")
    st.metric("Test accuracy", f"{acc:.2%}")
    st.metric("Test error rate", f"{1 - acc:.2%}")
    st.caption(f"Random Forest, 80/20 split, test set = {len(X_test)} sessions.")
    st.caption(f"Baseline (always predict 'no purchase'): {(~y_test).mean():.2%}")

st.title("🛒 Will this online shopper buy? ")
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "1. Data Overview", "2. Visualization", "3. Pre-processing",
    "4. Feature Importance", "5. Model", "6. Prediction"])

# ---------------- Tab 1 ----------------
with tab1:
    st.header("Online Shoppers Purchasing Intention")
    st.markdown(f"""
**Source:** UCI Machine Learning Repository - Sakar, C. & Kastro, Y. (2018). [{DATA_URL}]({DATA_URL}) (CC BY 4.0)

**Problem:** Most visitors of an online shop leave without buying anything. This app predicts from a visitor's
browsing behaviour whether the session will end with a **purchase**.

**Why it matters today:** E-commerce keeps growing, but conversion rates are low (here only about 15% of the
sessions end with a purchase). A shop that can recognise likely buyers early can show them offers or support,
and can find out why other visitors leave. Online retailers and marketing teams benefit from such a classifier.

**Each row** is one browsing session of one user (12,330 sessions over one year, each from a different user).
""")
    c1, c2 = st.columns(2)
    c1.markdown(f"**Target:** `{TARGET}` (True = the session ended with a purchase)")
    c2.markdown(f"**Predictive variables ({len(FEATURES)}):** " + ", ".join(f"`{c}`" for c in FEATURES))
    st.caption("Not used: " + ", ".join(DROPPED) + " - they are anonymous ID codes "
               "(e.g. Browser = 2) with no meaning a user could enter in the prediction tab.")

    st.subheader("Data preview")
    st.dataframe(raw.head(20))
    st.write(f"**Shape:** {raw.shape[0]} rows x {raw.shape[1]} columns")
    c1, c2 = st.columns([1, 2])
    c1.write("**Data types**")
    c1.dataframe(raw.dtypes.astype(str).rename("dtype"))
    c2.write("**Summary statistics**")
    c2.dataframe(raw.describe().T.round(2))

    st.subheader("Class distribution of the target")
    c1, c2 = st.columns([2, 1])
    counts = raw[TARGET].value_counts()
    fig, ax = plt.subplots(figsize=(5, 3))
    sns.countplot(x=TARGET, data=raw, ax=ax)
    ax.set_title("Purchase (Revenue) vs no purchase")
    ax.set_xlabel("Revenue")
    ax.set_ylabel("Number of sessions")
    c1.pyplot(fig)
    c2.dataframe(counts)
    c2.write(f"Only **{counts[True] / counts.sum():.1%}** of the sessions end with a purchase, so the classes "
             "are imbalanced. A model that always says 'no' would already be about 85% accurate, so we "
             "compare our accuracy with this baseline.")

# ---------------- Tab 2 ----------------
with tab2:
    st.header("Data Visualization")

    c1, c2 = st.columns([2, 1])
    fig, ax = plt.subplots(figsize=(6, 3.5))
    sns.histplot(df["ProductRelated_Duration"], bins=60, ax=ax)
    ax.set_title("Histogram: time spent on product pages")
    ax.set_xlabel("ProductRelated_Duration (seconds)")
    ax.set_ylabel("Number of sessions")
    c1.pyplot(fig)
    c2.markdown("""
**What it shows:** how long visitors spend on product pages in one session.

**Observation:** the distribution is strongly right-skewed (skewness ≈ 7). Most sessions last under
25 minutes (median ≈ 10 min), but a few go up to ~18 hours, which are clear outliers.

**Meaning:** a distance-based model like kNN would be dominated by these extreme values; Random Forest
splits on thresholds, so skewness and outliers are not a problem for it.
""")

    c1, c2 = st.columns([2, 1])
    fig, ax = plt.subplots(figsize=(6, 3.5))
    sns.boxplot(x=TARGET, y="PageValues", data=df, ax=ax)
    ax.set_title("Box plot: PageValues by purchase class")
    ax.set_xlabel("Revenue (purchase)")
    ax.set_ylabel("PageValues")
    c1.pyplot(fig)
    c2.markdown("""
**What it shows:** the 'page value' (average value of the pages visited before a purchase) for buyers and
non-buyers.

**Observation:** for non-buyers the box is almost flat at 0 (88% of them have PageValues = 0), while
buyers have a median of ≈ 17 and a much wider spread.

**Meaning:** PageValues separates the two classes very well, so we expect it to be the most
important predictor.
""")

    c1, c2 = st.columns([2, 1])
    fig, ax = plt.subplots(figsize=(6, 3.5))
    sns.scatterplot(x="BounceRates", y="ExitRates", hue=TARGET, data=df, alpha=0.4, s=12, ax=ax)
    ax.set_title("Scatter plot: BounceRates vs ExitRates")
    ax.set_xlabel("BounceRates")
    ax.set_ylabel("ExitRates")
    c1.pyplot(fig)
    c2.markdown("""
**What it shows:** the two 'leaving' metrics of each session, coloured by purchase.

**Observation:** the points lie close to a line, so the two variables are strongly related
(correlation ≈ 0.90). Buyers (orange) are concentrated in the lower-left corner: low bounce and exit rates.

**Meaning:** high exit/bounce rates point to 'no purchase'. Because the two variables carry almost the same
information, one of them is partly redundant (see the heatmap in Tab 3).
""")

    st.subheader("Explore yourself")
    var = st.selectbox("Numeric variable for a box plot by class", NUM_COLS, index=7)
    fig, ax = plt.subplots(figsize=(6, 3))
    sns.boxplot(x=TARGET, y=var, data=df, ax=ax)
    ax.set_title(f"{var} by purchase class")
    st.pyplot(fig)

# ---------------- Tab 3 ----------------
with tab3:
    st.header("Data Pre-processing")

    st.subheader("1. Missing values and duplicates")
    c1, c2 = st.columns(2)
    c1.dataframe(raw.isna().sum().rename("missing values"))
    c2.markdown(f"""
The dataset has **no missing values** in any column, so no imputation is needed.

It does contain **{raw.duplicated().sum()} duplicate rows**. Identical sessions would be counted twice and
could even end up in both the training and the test set, so we removed them.
Removing exact duplicates learns nothing from the data, so it is safe to do before the split.

- Before: **{raw.shape[0]}** rows
- After: **{df.shape[0]}** rows
""")

    st.subheader("2. Correlation analysis")
    c1, c2 = st.columns([3, 2])
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(df[NUM_COLS].corr(), annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
    ax.set_title("Correlation of numeric variables")
    c1.pyplot(fig)
    c2.markdown("""
**Strongly related pairs:**
- BounceRates - ExitRates: **0.90**
- ProductRelated - ProductRelated_Duration: **0.86**
- Informational - Informational_Duration: 0.62
- Administrative - Administrative_Duration: 0.60

The page counts and their durations are naturally related: more pages visited means more time spent.
BounceRates and ExitRates are almost redundant.

**Decision:** we keep all variables. Random Forest is not harmed by correlated inputs (it just
shares the importance between them), and the dataset has only 10 numeric variables,
so PCA is not needed.
""")

    st.subheader("3. Encoding of categorical variables")
    c1, c2 = st.columns(2)
    sample = df[CAT_COLS + BOOL_COLS].head(5)
    c1.write("**Before** (text categories)")
    c1.dataframe(sample)
    c2.write("**After** one-hot encoding (demo on 5 rows)")
    c2.dataframe(pd.get_dummies(sample, columns=CAT_COLS).astype(int))
    st.markdown("""
scikit-learn models need numbers, so `Month` and `VisitorType` are turned into 0/1 columns with
**one-hot encoding**. We did not use simple numbers (Feb = 1, Mar = 2, ...) because that would invent an order and
distances between categories. `Weekend` is already True/False and is used as 0/1.

**No data leakage:** in the model (Tab 5) the `OneHotEncoder` is a step of the Pipeline, so it learns the list of
categories from the training set only, and `handle_unknown='ignore'` handles unseen categories.
""")

    st.subheader("4. Scale check")
    st.dataframe(df[NUM_COLS].describe().T[["min", "max", "mean", "std"]].round(3))
    st.markdown("""
The ranges are very different: rates such as BounceRates lie between 0 and 0.2, while durations go
up to ~64,000 seconds.

**Decision: no normalization.** We use **Random Forest**, which splits each feature on a threshold
(e.g. PageValues > 5). Scaling does not change the order of the values, so the splits and the predictions
stay the same. Normalization would be necessary for kNN, which is distance-based and would be dominated by the
duration columns.
""")

# ---------------- Tab 4 ----------------
with tab4:
    st.header("Feature Importance (Random Forest)")
    names = model.named_steps["pre"].get_feature_names_out()
    imp = pd.Series(model.named_steps["rf"].feature_importances_, index=names)
    # Sum the one-hot columns back to their original variable so the ranking is easy to read.
    imp = imp.groupby(lambda n: next((c for c in CAT_COLS if n.startswith(c + "_")), n)).sum()
    imp = imp.sort_values(ascending=False).rename("importance")

    st.markdown("""
**Why this technique:** our predictors are a mix of numeric and categorical variables. Random Forest importance
works for both types and comes from the same model we use for prediction. It is computed from the model that was
fitted on the **training set only** (`random_state=42`). The importances of the one-hot columns of a
category (e.g. Month_Nov, Month_Dec, ...) are summed back into one value per original variable.
""")
    c1, c2 = st.columns([1, 2])
    c1.dataframe(imp.round(4))
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(x=imp.values, y=imp.index, ax=ax)
    ax.set_title("Random Forest feature importance")
    ax.set_xlabel("Importance (mean decrease in impurity)")
    ax.set_ylabel("")
    c2.pyplot(fig)

    st.markdown(f"""
**Interpretation:**
- **{imp.index[0]}** is by far the most important variable ({imp.iloc[0]:.0%} of the total importance). This
  matches the box plot in Tab 2, where buyers had clearly higher page values than non-buyers.
- **ExitRates**, **ProductRelated_Duration** and **ProductRelated** follow: visitors who look at many products for
  a long time and do not leave quickly are more likely to buy. This fits the scatter plot in Tab 2.
- **{", ".join(imp.index[-3:])}** are the least important. A weekend visit or the closeness to a special day
  barely changes the purchase decision.

This ranking makes sense: a shopper's behaviour in the session (which pages, how long, whether they leave)
says more than calendar information.
""")

# ---------------- Tab 5 ----------------
with tab5:
    st.header("Classification Model: Random Forest")
    st.markdown(f"""
**Train/test split:** 80% training ({len(X_train)} sessions) / 20% test ({len(X_test)} sessions),
`random_state=42`, stratified so both sets have the same share of buyers.

**Pipeline:** `OneHotEncoder` (Month, VisitorType) → `RandomForestClassifier(n_estimators=200, random_state=42)`.
The encoder is fitted on the training set only, and the same fitted Pipeline is used for the test set and
for the user's input in Tab 6, so there is **no data leakage**. As decided in Tab 3, no scaling is applied.

**Why Random Forest:** it handles numeric and encoded categorical variables together, needs no scaling
despite the very different ranges and skewed durations, is robust to outliers and gives us feature importances.
kNN would need scaling and would suffer from the skewed distributions.
""")
    c1, c2 = st.columns(2)
    c1.subheader("Confusion matrix (test set)")
    fig, ax = plt.subplots(figsize=(4, 3))
    sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d", cmap="Blues",
                xticklabels=["No purchase", "Purchase"], yticklabels=["No purchase", "Purchase"], ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    c1.pyplot(fig)
    c2.subheader("Classification report")
    c2.dataframe(pd.DataFrame(classification_report(y_test, y_pred, output_dict=True)).T.round(3))
    st.info(f"Test accuracy **{acc:.2%}** (error rate {1 - acc:.2%}) vs baseline **{(~y_test).mean():.2%}**. "
            "Accuracy alone flatters imbalanced data: the report shows the model finds buyers less reliably "
            "(lower recall for True) than non-buyers.")

# ---------------- Tab 6 ----------------
with tab6:
    st.header("Make a Prediction")
    left, right = st.columns([2, 1])
    with left.form("predict"):
        st.write("Enter the values of one browsing session:")
        c1, c2, c3 = st.columns(3)
        inp = {}
        for i, col in enumerate(NUM_COLS):
            target_col = [c1, c2, c3][i % 3]
            is_int = pd.api.types.is_integer_dtype(df[col])
            inp[col] = target_col.number_input(
                col, min_value=0 if is_int else 0.0,
                max_value=int(df[col].max()) if is_int else float(df[col].max()),
                value=int(df[col].median()) if is_int else float(df[col].median()),
                step=1 if is_int else None, format=None if is_int else "%.4f")
        inp["Month"] = c1.selectbox("Month", sorted(df["Month"].unique()))
        inp["VisitorType"] = c2.selectbox("VisitorType", sorted(df["VisitorType"].unique()))
        inp["Weekend"] = c3.checkbox("Weekend")
        submitted = st.form_submit_button("Predict")

    right.metric("Model accuracy", f"{acc:.2%}")
    right.metric("Error rate", f"{1 - acc:.2%}")
    if submitted:
        X_new = pd.DataFrame([inp])[FEATURES]
        # Same fitted Pipeline as in Tab 5, so the input is encoded exactly like the training data.
        proba = model.predict_proba(X_new)[0]
        p_buy = proba[list(model.classes_).index(True)]
        if p_buy >= 0.5:
            right.success(f"Prediction: **PURCHASE** ({p_buy:.0%} probability)")
        else:
            right.error(f"Prediction: **NO PURCHASE** ({1 - p_buy:.0%} probability)")
        right.progress(float(p_buy), text=f"Purchase probability: {p_buy:.1%}")
