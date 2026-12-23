import os
import pickle
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline


class MLGradingModel:
    """Domain-independent ML grading model trained on multi-dimensional semantic similarity features."""

    MODEL_VERSION = "feature_gbm_v3"

    def __init__(self, model_path="data/grading_model.pkl"):
        self.model_path = model_path
        self.feature_regressor = GradientBoostingRegressor(
            n_estimators=120,
            max_depth=3,
            learning_rate=0.06,
            random_state=42,
        )
        self._is_fitted = False
        self.model = Pipeline([
            ("tfidf", TfidfVectorizer()),
            ("regression", Ridge()),
        ])
        self._ensure_feature_model()

    def _target_formula(self, cc, pc, sa, gs, cs, comp):
        if (cc < 0.12 and pc < 0.04 and gs < 0.10) or (cc < 0.07 and gs < 0.07):
            return 0.0
        norm_sent = min(1.0, sa / 0.48)
        norm_global = min(1.0, gs / 0.42)
        norm_phrase = min(1.0, pc / 0.58)
        gated_char = cs * min(1.0, (cc + gs) / 0.28)
        raw = (
            0.38 * cc
            + 0.24 * norm_sent
            + 0.16 * norm_global
            + 0.13 * norm_phrase
            + 0.09 * gated_char
        ) * comp
        return min(100.0, max(0.0, raw * 100.0))

    def _generate_calibration_dataset(self):
        rng = np.random.default_rng(42)
        rows = []

        # 1. Exact & near-exact matches
        for _ in range(90):
            cc = rng.uniform(0.88, 1.0)
            pc = rng.uniform(0.65, 1.0)
            sa = rng.uniform(0.48, 1.0)
            gs = rng.uniform(0.45, 1.0)
            cs = rng.uniform(0.70, 1.0)
            comp = rng.uniform(0.92, 1.0)
            rows.append([cc, pc, sa, gs, cs, comp, self._target_formula(cc, pc, sa, gs, cs, comp)])

        # 2. Strong original answers in student's own words
        for _ in range(160):
            cc = rng.uniform(0.65, 0.90)
            pc = rng.uniform(0.28, 0.68)
            sa = rng.uniform(0.30, 0.58)
            gs = rng.uniform(0.22, 0.52)
            cs = rng.uniform(0.45, 0.78)
            comp = rng.uniform(0.88, 1.0)
            rows.append([cc, pc, sa, gs, cs, comp, self._target_formula(cc, pc, sa, gs, cs, comp)])

        # 3. Moderate / partial coverage answers
        for _ in range(150):
            cc = rng.uniform(0.32, 0.66)
            pc = rng.uniform(0.10, 0.38)
            sa = rng.uniform(0.16, 0.36)
            gs = rng.uniform(0.12, 0.32)
            cs = rng.uniform(0.30, 0.58)
            comp = rng.uniform(0.60, 1.0)
            rows.append([cc, pc, sa, gs, cs, comp, self._target_formula(cc, pc, sa, gs, cs, comp)])

        # 4. Weak / brief stubs
        for _ in range(110):
            cc = rng.uniform(0.10, 0.35)
            pc = rng.uniform(0.0, 0.15)
            sa = rng.uniform(0.06, 0.20)
            gs = rng.uniform(0.05, 0.18)
            cs = rng.uniform(0.15, 0.40)
            comp = rng.uniform(0.18, 0.75)
            rows.append([cc, pc, sa, gs, cs, comp, self._target_formula(cc, pc, sa, gs, cs, comp)])

        # 5. Off-topic / wrong subject answers
        for _ in range(100):
            cc = rng.uniform(0.0, 0.11)
            pc = rng.uniform(0.0, 0.035)
            sa = rng.uniform(0.0, 0.08)
            gs = rng.uniform(0.0, 0.09)
            cs = rng.uniform(0.0, 0.38)
            comp = rng.uniform(0.0, 1.0)
            rows.append([cc, pc, sa, gs, cs, comp, 0.0])

        data = np.array(rows, dtype=float)
        return data[:, :6], data[:, 6]

    def _ensure_feature_model(self):
        if self.model_path and os.path.exists(self.model_path):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    with open(self.model_path, "rb") as f:
                        payload = pickle.load(f)
                if isinstance(payload, dict) and payload.get("version") == self.MODEL_VERSION:
                    self.feature_regressor = payload["regressor"]
                    self._is_fitted = True
                    return
            except Exception:
                pass

        X, y = self._generate_calibration_dataset()
        self.feature_regressor.fit(X, y)
        self._is_fitted = True
        if self.model_path:
            try:
                os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
                with open(self.model_path, "wb") as f:
                    pickle.dump(
                        {"version": self.MODEL_VERSION, "regressor": self.feature_regressor},
                        f,
                    )
            except Exception:
                pass

    def predict_from_features(self, features, max_marks):
        if features.get("exact_match"):
            return round(float(max_marks), 2)

        cc = features.get("concept_coverage", 0.0)
        pc = features.get("phrase_coverage", 0.0)
        gs = features.get("global_stem_similarity", 0.0)
        if (cc < 0.12 and pc < 0.04 and gs < 0.10) or (cc < 0.07 and gs < 0.07):
            return 0.0

        vector = np.array([[
            cc,
            pc,
            features.get("sentence_alignment", 0.0),
            gs,
            features.get("char_similarity", 0.0),
            features.get("completeness", 0.0),
        ]], dtype=float)

        predicted_pct = float(self.feature_regressor.predict(vector)[0])
        predicted_pct = max(0.0, min(100.0, predicted_pct))
        return round((predicted_pct / 100.0) * float(max_marks), 2)

    def train_model(self, dataset_path):
        data = pd.read_csv(dataset_path)
        self.model.fit(data["answer"], data["marks"])

    def predict_marks(self, student_answer, max_marks):
        prediction = self.model.predict([student_answer])[0]
        prediction = max(0, min(prediction, max_marks))
        return round(float(prediction), 2)

    def save_model(self, model_path):
        with open(model_path, "wb") as file:
            pickle.dump(
                {"version": self.MODEL_VERSION, "regressor": self.feature_regressor},
                file,
            )

    def load_model(self, model_path):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with open(model_path, "rb") as file:
                payload = pickle.load(file)
        if isinstance(payload, dict) and "regressor" in payload:
            self.feature_regressor = payload["regressor"]
            self._is_fitted = True
        else:
            self.model = payload
