from modules.evaluation_engine import EvaluationEngine
from modules.ml_model import MLGradingModel


class AIGrader:
    """Combines multi-signal NLP semantic evaluation and ML feature regression to score student answers."""

    def __init__(self):
        self.evaluation_engine = EvaluationEngine()
        self.ml_model = MLGradingModel()

    def grade_answer(self, student_answer, reference_answer, max_marks, question=""):
        if not student_answer or not student_answer.strip():
            return {
                "similarity": 0.0,
                "similarity_marks": 0.0,
                "ml_marks": 0.0,
                "final_marks": 0.0,
                "matched_concepts": [],
                "missing_concepts": [],
            }

        similarity_result = self.evaluation_engine.evaluate_answer(
            student_answer,
            reference_answer,
            max_marks,
            question=question,
        )

        features = similarity_result.get("features", {})
        nlp_marks = float(similarity_result["marks"])
        ml_marks = float(self.ml_model.predict_from_features(features, max_marks))

        if features.get("exact_match"):
            final_marks = round(float(max_marks), 2)
            ml_marks = final_marks
            similarity = 100.0
        elif nlp_marks == 0.0 and ml_marks == 0.0:
            final_marks = 0.0
            similarity = 0.0
        else:
            blended = 0.65 * nlp_marks + 0.35 * ml_marks
            final_marks = round(max(0.0, min(float(max_marks), blended)), 2)
            similarity = round((final_marks / float(max_marks)) * 100.0, 2) if max_marks > 0 else 0.0

        return {
            "similarity": similarity,
            "similarity_marks": round(nlp_marks, 2),
            "ml_marks": round(ml_marks, 2),
            "final_marks": final_marks,
            "matched_concepts": features.get("matched_concepts", []),
            "missing_concepts": features.get("missing_concepts", []),
        }
