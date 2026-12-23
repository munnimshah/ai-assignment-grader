import unittest
from modules.ai_grader import AIGrader
from modules.evaluation_engine import EvaluationEngine


class TestEvaluationEngine(unittest.TestCase):
    def setUp(self):
        self.engine = EvaluationEngine()
        self.grader = AIGrader()

    def test_identical_answers(self):
        result = self.engine.evaluate_answer(
            "Artificial Intelligence enables machines to learn.",
            "Artificial Intelligence enables machines to learn.",
            10,
        )
        self.assertEqual(result["similarity"], 100.0)
        self.assertEqual(result["marks"], 10.0)

    def test_different_answers(self):
        result = self.engine.evaluate_answer(
            "Artificial Intelligence",
            "Cooking food in a kitchen",
            10,
        )
        self.assertEqual(result["similarity"], 0.0)
        self.assertEqual(result["marks"], 0.0)

    def test_empty_answer(self):
        result = self.engine.evaluate_answer("", "Artificial Intelligence", 10)
        self.assertEqual(result["marks"], 0)
        self.assertEqual(result["similarity"], 0)

    def test_closeness_monotonic_ranking(self):
        ref = (
            "Responsible citizenship involves obeying laws, protecting public property, "
            "respecting diversity and fundamental rights, voting in democratic elections, "
            "and participating in community welfare."
        )
        close_ans = (
            "A responsible citizen obeys national laws, protects public property, "
            "respects human rights and cultural diversity, votes responsibly in democratic "
            "elections, and contributes actively to community welfare and society."
        )
        partial_ans = (
            "Citizenship means obeying laws of the country and voting during elections."
        )
        irrelevant_ans = (
            "#include <iostream>\nusing namespace std;\nvoid bubbleSort(int arr[], int n) {}"
        )

        r_close = self.grader.grade_answer(close_ans, ref, 10)
        r_partial = self.grader.grade_answer(partial_ans, ref, 10)
        r_irrel = self.grader.grade_answer(irrelevant_ans, ref, 10)

        self.assertGreater(r_close["final_marks"], 7.5)
        self.assertGreater(r_close["final_marks"], r_partial["final_marks"])
        self.assertGreater(r_partial["final_marks"], r_irrel["final_marks"])
        self.assertEqual(r_irrel["final_marks"], 0.0)
        self.assertIsNotNone(r_close["ml_marks"])


if __name__ == "__main__":
    unittest.main()
