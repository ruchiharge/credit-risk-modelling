import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    roc_auc_score,
    classification_report,
    confusion_matrix,
    roc_curve
)

from imblearn.over_sampling import SMOTE


df = pd.read_csv("german_credit_data.csv")

df = df.drop(columns=['Unnamed: 0'])

df['Saving accounts'] = df['Saving accounts'].fillna('unknown')
df['Checking account'] = df['Checking account'].fillna('unknown')

df['Credit Risk'] = df['Credit Risk'].map({1: 0, 2: 1})
df = df.rename(columns={'Credit Risk': 'Default'})

print("\nDefault Distribution:")
print(df['Default'].value_counts())

sns.countplot(x='Default', data=df)
plt.title("Default Distribution")
plt.show()


X = df.drop("Default", axis=1)
y = df["Default"]

categorical_cols = X.select_dtypes(include=['object']).columns
numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols)
    ]
)


X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)


smote = SMOTE(random_state=42)

X_train_resampled, y_train_resampled = smote.fit_resample(
    X_train_processed, y_train
)


log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train_resampled, y_train_resampled)

y_prob_log = log_model.predict_proba(X_test_processed)[:, 1]
y_pred_log = log_model.predict(X_test_processed)

print("\nLogistic Regression Results")
print("AUC:", roc_auc_score(y_test, y_prob_log))
print(classification_report(y_test, y_pred_log))


fpr, tpr, _ = roc_curve(y_test, y_prob_log)

plt.figure()
plt.plot(fpr, tpr)
plt.plot([0, 1], [0, 1], linestyle='--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Logistic Regression")
plt.show()


cm = confusion_matrix(y_test, y_pred_log)

plt.figure()
sns.heatmap(cm, annot=True, fmt='d')
plt.title("Confusion Matrix - Logistic Regression")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()


rf_model = RandomForestClassifier(
    n_estimators=300,
    random_state=42
)

rf_model.fit(X_train_resampled, y_train_resampled)

y_prob_rf = rf_model.predict_proba(X_test_processed)[:, 1]

print("\nRandom Forest AUC:",
      roc_auc_score(y_test, y_prob_rf))


xgb_model = XGBClassifier(
    eval_metric='logloss',
    random_state=42
)

xgb_model.fit(X_train_resampled, y_train_resampled)

y_prob_xgb = xgb_model.predict_proba(X_test_processed)[:, 1]

print("XGBoost AUC:",
      roc_auc_score(y_test, y_prob_xgb))


feature_names = preprocessor.get_feature_names_out()

coef_df = pd.DataFrame({
    "Feature": feature_names,
    "Coefficient": log_model.coef_[0]
})

coef_df = coef_df.sort_values(by="Coefficient", ascending=False)

print("\nTop Risk Increasing Features:")
print(coef_df.head(10))

print("\nTop Risk Reducing Features:")
print(coef_df.tail(10))


threshold = 0.4
y_pred_custom = (y_prob_log > threshold).astype(int)

print("\nClassification Report (Threshold = 0.4)")
print(classification_report(y_test, y_pred_custom))


LGD = 0.45
EAD = X_test['Credit amount'].values
PD = y_prob_log

expected_loss = PD * LGD * EAD

print("\nAverage Expected Loss:",np.mean(expected_loss))

print("Total Portfolio Expected Loss:",np.sum(expected_loss))
