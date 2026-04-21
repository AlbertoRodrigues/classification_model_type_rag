from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer


def create_tfidf():
    return TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        min_df=1
    )


def create_models():
    return {
        "logreg": CalibratedClassifierCV(
            LogisticRegression(max_iter=1000),
            method='sigmoid',
            cv=3
        ),
        "naive_bayes": CalibratedClassifierCV(
            MultinomialNB(),
            method='sigmoid',
            cv=3
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42
        )
    }
