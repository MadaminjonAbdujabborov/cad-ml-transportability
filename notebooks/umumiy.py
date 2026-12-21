"""
Loyihaning barcha notebook'lari uchun umumiy funksiyalar.

Bu faylda ma'lumotni yuklash va tuzatish, ishlov berish pipeline'i, modellar va ularning
giperparametr grid'lari hamda metrikalar joylashgan. Barcha notebook'lar shu fayldan
foydalanadi, shuning uchun har bir tajribada ishlov berish bir xil bo'ladi.
Metodologiya: manuscript/metodologiya_rejasi_v1.md
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import rankdata
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

SEED = 42
KLINIKALAR = ["Cleveland", "Hungary", "Switzerland", "VA Long Beach"]

# ---------------------------------------------------------------------------
# Belgilar (metodologiya rejasi, 3-bo'lim)
# ---------------------------------------------------------------------------
RAQAMLI = ["age", "trestbps", "chol", "thalch", "oldpeak"]
IKKILIK = ["sex", "fbs", "exang"]
KATEGORIAL = ["cp", "restecg"]
ASOSIY_BELGILAR = RAQAMLI + IKKILIK + KATEGORIAL          # 10 ta belgi (asosiy model)
SLOPE_BILAN = ASOSIY_BELGILAR + ["slope"]                  # 11 ta belgi (sezgirlik tahlili)

# Rasmlar uchun ranglar (bir xil tartibda, rang ko'r odamlar uchun ham tekshirilgan palitra)
RANGLAR = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]


# ---------------------------------------------------------------------------
# Ma'lumotni yuklash
# ---------------------------------------------------------------------------
def asosiy_datasetni_yuklash(fayl):
    """Asosiy datasetni (920 bemor) yuklaydi va 01_data_audit'da aniqlangan tuzatishlarni kiritadi."""
    df = pd.read_csv(fayl)
    df.loc[df["id"] == 304, "dataset"] = "Hungary"           # klinika belgisidagi xato
    for c in ["chol", "trestbps"]:                           # yashirin yetishmayotgan qiymatlar
        df[c] = df[c].astype(float)
        df.loc[df[c] == 0, c] = np.nan
    df["sex"] = (df["sex"] == "Male").astype(float)          # 1 = erkak, 0 = ayol
    for c in ["fbs", "exang"]:                               # True/False -> 1/0, bo'sh -> NaN
        df[c] = df[c].map({True: 1.0, False: 0.0, "TRUE": 1.0, "FALSE": 0.0, "True": 1.0, "False": 0.0})
    for c in ["cp", "restecg", "slope"]:                     # matnli kategoriyalar (bo'sh -> NaN)
        df[c] = df[c].astype(object).where(df[c].notna(), np.nan)
    df["target"] = (df["num"] > 0).astype(int)               # 1 = koronar kasallik bor
    return df


def qoshimcha_datasetni_yuklash(fayl):
    """Qo'shimcha datasetni (1025 qator) yuklaydi.

    01_data_audit'da target teskari kodlangani aniqlangan (1 = kasallik yo'q).
    Shu sababli UCI kodlashiga qaytaramiz: target = 1 kasallik bor degani.
    """
    q = pd.read_csv(fayl)
    q["target"] = 1 - q["target"]
    return q


# ---------------------------------------------------------------------------
# Ishlov berish pipeline'i
# ---------------------------------------------------------------------------
def tayyorlovchi(belgilar):
    """Belgilar ro'yxatiga mos ColumnTransformer qaytaradi.

    Bu pipeline faqat o'qitish to'plamida o'rganiladi (fit). Mediana, eng ko'p uchraydigan
    qiymat va standartlashtirish parametrlari test ma'lumotidan olinmaydi.
    """
    raqamli = [c for c in belgilar if c in RAQAMLI]
    ikkilik = [c for c in belgilar if c in IKKILIK]
    kategorial = [c for c in belgilar if c in KATEGORIAL + ["slope"]]
    return ColumnTransformer([
        ("raqamli", Pipeline([("toldirish", SimpleImputer(strategy="median")),
                              ("masshtab", StandardScaler())]), raqamli),
        ("ikkilik", SimpleImputer(strategy="most_frequent"), ikkilik),
        ("kategorial", Pipeline([("toldirish", SimpleImputer(strategy="most_frequent")),
                                 ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
         kategorial),
    ])


# ---------------------------------------------------------------------------
# Modellar va giperparametr grid'lari (metodologiya rejasi, 4-bo'lim)
# ---------------------------------------------------------------------------
def modellar():
    """{nomi: (model, grid)} lug'atini qaytaradi."""
    return {
        "Logistic Regression": (
            LogisticRegression(max_iter=5000),
            {"model__C": [0.01, 0.1, 1, 10]}),
        "Random Forest": (
            RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=1),
            {"model__max_depth": [None, 5], "model__min_samples_leaf": [1, 5]}),
        "XGBoost": (
            XGBClassifier(n_estimators=200, subsample=0.8, colsample_bytree=0.8,
                          eval_metric="logloss", random_state=SEED, n_jobs=1, verbosity=0),
            {"model__max_depth": [2, 4], "model__learning_rate": [0.05, 0.1]}),
        # SVM ehtimol bermaydi, shuning uchun Platt usuli (sigmoid kalibrlash) bilan o'raladi
        "SVM": (
            CalibratedClassifierCV(SVC(kernel="rbf", random_state=SEED), method="sigmoid",
                                   cv=5, ensemble=False),
            {"model__estimator__C": [0.1, 1, 10]}),
        "MLP": (
            MLPClassifier(max_iter=2000, early_stopping=True, random_state=SEED),
            {"model__hidden_layer_sizes": [(16,), (32, 16)], "model__alpha": [1e-3, 1e-2]}),
    }


def sozlangan_model(model, grid, belgilar, seed=SEED):
    """Pipeline (ishlov berish + model) va ichki 5-fold grid search'ni birlashtiradi."""
    pipe = Pipeline([("tayyorlash", tayyorlovchi(belgilar)), ("model", clone(model))])
    ichki_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    return GridSearchCV(pipe, grid, scoring="roc_auc", cv=ichki_cv, n_jobs=-1, refit=True)


def sezgirlik_chegarasi(model, X, y, maqsad=0.90, seed=SEED):
    """Faqat o'qitish to'plamidan foydalanib, sezgirlik >= maqsad bo'ladigan chegarani topadi.

    O'qitish to'plamida ichki 5-fold out-of-fold bashoratlar olinadi. Chegara sifatida
    kasal bemorlar bashoratlarining (1 - maqsad) kvantili tanlanadi.
    """
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    p = cross_val_predict(clone(model), X, y, cv=cv, method="predict_proba")[:, 1]
    return float(np.quantile(p[np.asarray(y) == 1], 1 - maqsad))


# ---------------------------------------------------------------------------
# Metrikalar (tez hisoblanishi uchun numpy'da yozilgan)
# ---------------------------------------------------------------------------
def auc(y, p):
    """ROC-AUC (Mann-Whitney formulasi orqali)."""
    y = np.asarray(y)
    n1 = y.sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:          # bir sinf yo'q bo'lsa AUC aniqlanmaydi (kichik bootstrap namunalarida)
        return np.nan
    r = rankdata(p)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def chegara_metrikalari(y, yhat):
    """Sezgirlik, o'ziga xoslik, accuracy va F1."""
    y = np.asarray(y)
    yhat = np.asarray(yhat)
    tp = np.sum((y == 1) & (yhat == 1))
    tn = np.sum((y == 0) & (yhat == 0))
    fp = np.sum((y == 0) & (yhat == 1))
    fn = np.sum((y == 1) & (yhat == 0))
    sens = tp / (tp + fn) if tp + fn else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    acc = (tp + tn) / len(y)
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else np.nan
    return sens, spec, acc, f1


def kalibrlash(y, p, eps=1e-6):
    """Kalibrlash slope'i va calibration-in-the-large (CITL).

    Slope: logit(p) bo'yicha logistik regressiya koeffitsienti (ideal qiymati 1).
    CITL: slope 1 ga teng deb olingandagi intercept (ideal qiymati 0; musbat bo'lsa,
    model xavfni kam baholaydi).
    """
    y = np.asarray(y, dtype=float)
    lp = np.log(np.clip(p, eps, 1 - eps) / (1 - np.clip(p, eps, 1 - eps)))
    slope = LogisticRegression(C=1e10, max_iter=5000).fit(lp.reshape(-1, 1), y).coef_[0, 0]

    def nll(a):
        z = a + lp
        return np.sum(np.logaddexp(0, z) - y * z)

    citl = minimize_scalar(nll, bounds=(-10, 10), method="bounded").x
    return slope, citl


def takrorlar_boyicha(y, P, T=None):
    """Takroriy CV natijalari uchun metrikalar.

    P: (takrorlar, bemorlar) shaklidagi out-of-fold ehtimollar.
    T: xuddi shu shakldagi qaror chegaralari (sezgirlik >= 90% chegarasi) yoki None.
    Har bir takror uchun metrikalar hisoblanadi va ularning o'rtachasi qaytariladi.
    """
    y = np.asarray(y)
    qatorlar = []
    for r in range(P.shape[0]):
        yh = (P[r] >= T[r]).astype(int) if T is not None else None
        qatorlar.append(barcha_metrikalar(y, P[r], yh))
    return pd.DataFrame(qatorlar).mean()


def bootstrap_indekslar(n, B=1000, seed=SEED):
    """Bemorlar bo'yicha bootstrap indekslari (barcha modellar uchun bir xil)."""
    return np.random.default_rng(seed).integers(0, n, size=(B, n))


def bootstrap(y, P, T, indekslar):
    """Har bir bootstrap namunasi uchun takrorlar bo'yicha o'rtacha metrikalar (DataFrame)."""
    y = np.asarray(y)
    return pd.DataFrame([takrorlar_boyicha(y[ix], P[:, ix], None if T is None else T[:, ix])
                         for ix in indekslar])


def barcha_metrikalar(y, p, yhat_sezgir=None):
    """Bitta bashoratlar to'plami uchun barcha metrikalar (lug'at)."""
    y = np.asarray(y)
    p = np.asarray(p)
    sens, spec, acc, f1 = chegara_metrikalari(y, (p >= 0.5).astype(int))
    natija = {"AUC": auc(y, p), "Sensitivity": sens, "Specificity": spec,
              "Accuracy": acc, "F1": f1, "Brier": np.mean((p - y) ** 2)}
    if yhat_sezgir is not None:
        s2, sp2, a2, f2 = chegara_metrikalari(y, yhat_sezgir)
        natija.update({"Sensitivity@90": s2, "Specificity@90": sp2})
    return natija
