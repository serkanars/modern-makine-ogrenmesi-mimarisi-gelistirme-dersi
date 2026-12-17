from joblib import dump
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

veri = load_wine(as_frame=True)
X = veri.data[["alcohol", "color_intensity"]].to_numpy()
y = veri.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

model = RandomForestClassifier(n_estimators=30, random_state=42)
model.fit(X_train, y_train)
dump(model, "wine_test.joblib")
print("model dosyası hazır")