import argparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt
import joblib
import os


os.makedirs("models", exist_ok=True)
os.makedirs("output", exist_ok=True)




def preprocess(df):
    X = df.drop("Class", axis=1)
    y = df["Class"]


    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    joblib.dump(scaler, "models/preprocessor.joblib")


    return train_test_split(X_scaled, y, test_size=0.2, stratify=y, random_state=42)




def train_rf(path):
    df = pd.read_csv(path)


    X_train, X_test, y_train, y_test = preprocess(df)


    sm = SMOTE(random_state=42)
    X_train_res, y_train_res = sm.fit_resample(X_train, y_train)


    model = RandomForestClassifier(n_estimators=300, max_depth=12, n_jobs=-1)
    model.fit(X_train_res, y_train_res)
    joblib.dump(model, "models/rf_model.joblib")


    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]


    # Confusion matrix
    cm = confusion_matrix(y_test, preds)
    plt.figure()
    plt.imshow(cm, cmap="Blues")
    plt.title("RF Confusion Matrix")
    plt.savefig("output/rf_confusion.png", dpi=200)


    # ROC
    fpr, tpr, _ = roc_curve(y_test, probs)
    roc_auc = auc(fpr, tpr)
    plt.figure()
    plt.plot(fpr, tpr)
    plt.title(f"RF ROC AUC = {roc_auc:.4f}")
    plt.savefig("output/rf_roc.png", dpi=200)


    print(classification_report(y_test, preds))




if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, required=True)
    args = parser.parse_args()


    train_rf(args.data)
