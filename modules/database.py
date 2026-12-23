import json
import sqlite3
from datetime import datetime


class Database:
    """SQLite persistence layer for saved assignment rubrics and batch student grading results."""

    def __init__(self, database_path="data/grading_system.db"):
        self.database_path = database_path
        self.connection = sqlite3.connect(database_path)
        self.cursor = self.connection.cursor()
        self.create_table()

    def create_table(self):
        self.cursor.execute("""
            CREATE TABLE IF NOT EXISTS assignments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                subject TEXT NOT NULL DEFAULT 'General',
                total_marks REAL NOT NULL,
                questions_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)

        self.cursor.execute("""
            CREATE TABLE IF NOT EXISTS results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_name TEXT,
                registration_number TEXT,
                question TEXT,
                similarity REAL,
                nlp_marks REAL,
                ml_marks REAL,
                final_marks REAL,
                performance TEXT,
                feedback TEXT,
                batch_id TEXT NOT NULL DEFAULT 'legacy',
                submission_id TEXT NOT NULL DEFAULT '',
                file_name TEXT NOT NULL DEFAULT '',
                max_marks REAL NOT NULL DEFAULT 0,
                assignment_title TEXT NOT NULL DEFAULT '',
                graded_at TEXT NOT NULL DEFAULT ''
            )
        """)

        self.cursor.execute("PRAGMA table_info(results)")
        existing_columns = {column[1] for column in self.cursor.fetchall()}

        migrations = [
            ("batch_id", "TEXT NOT NULL DEFAULT 'legacy'"),
            ("submission_id", "TEXT NOT NULL DEFAULT ''"),
            ("file_name", "TEXT NOT NULL DEFAULT ''"),
            ("max_marks", "REAL NOT NULL DEFAULT 0"),
            ("assignment_title", "TEXT NOT NULL DEFAULT ''"),
            ("graded_at", "TEXT NOT NULL DEFAULT ''"),
        ]
        for col_name, col_def in migrations:
            if col_name not in existing_columns:
                self.cursor.execute(f"ALTER TABLE results ADD COLUMN {col_name} {col_def}")

        self.cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_results_batch
            ON results(batch_id)
        """)
        self.cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_results_submission
            ON results(submission_id)
        """)
        self.connection.commit()

    def save_assignment(self, title, subject, total_marks, questions):
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        questions_json = json.dumps(questions, ensure_ascii=False)
        self.cursor.execute(
            """
            INSERT INTO assignments (title, subject, total_marks, questions_json, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (title.strip(), (subject or "General").strip(), float(total_marks), questions_json, now_str),
        )
        self.connection.commit()
        return self.cursor.lastrowid

    def get_latest_assignment(self):
        self.cursor.execute(
            """
            SELECT id, title, subject, total_marks, questions_json, created_at
            FROM assignments
            ORDER BY id DESC
            LIMIT 1
            """
        )
        row = self.cursor.fetchone()
        return self._parse_assignment_row(row) if row else None

    def get_all_assignments(self):
        self.cursor.execute(
            """
            SELECT id, title, subject, total_marks, questions_json, created_at
            FROM assignments
            ORDER BY id DESC
            """
        )
        return [self._parse_assignment_row(r) for r in self.cursor.fetchall()]

    def _parse_assignment_row(self, row):
        try:
            questions = json.loads(row[4])
        except Exception:
            questions = []
        return {
            "id": row[0],
            "title": row[1],
            "subject": row[2],
            "total_marks": row[3],
            "questions": questions,
            "created_at": row[5],
        }

    def save_result(self, result, batch_id="legacy"):
        now_str = result.get("graded_at") or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.cursor.execute(
            """
            INSERT INTO results (
                student_name, registration_number, question,
                similarity, nlp_marks, ml_marks, final_marks,
                performance, feedback, batch_id,
                submission_id, file_name, max_marks,
                assignment_title, graded_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                result["student_name"],
                result["registration_number"],
                result["question"],
                result["similarity"],
                result["nlp_marks"],
                result["ml_marks"],
                result["final_marks"],
                result["performance"],
                result["feedback"],
                batch_id,
                result.get("submission_id", ""),
                result.get("file_name", ""),
                float(result.get("max_marks", 0)),
                result.get("assignment_title", ""),
                now_str,
            ),
        )
        self.connection.commit()

    def get_results(self, batch_id=None):
        select_cols = """
            id, student_name, registration_number, question,
            similarity, nlp_marks, ml_marks, final_marks,
            performance, feedback, batch_id
        """
        if batch_id is None:
            self.cursor.execute(f"SELECT {select_cols} FROM results ORDER BY id ASC")
        else:
            self.cursor.execute(
                f"SELECT {select_cols} FROM results WHERE batch_id = ? ORDER BY id ASC",
                (batch_id,),
            )
        return self.cursor.fetchall()

    def get_detailed_results(self, batch_id=None):
        cols = [
            "id", "student_name", "registration_number", "question",
            "similarity", "nlp_marks", "ml_marks", "final_marks",
            "performance", "feedback", "batch_id", "submission_id",
            "file_name", "max_marks", "assignment_title", "graded_at",
        ]
        col_sql = ", ".join(cols)
        if batch_id is None:
            self.cursor.execute(f"SELECT {col_sql} FROM results ORDER BY id ASC")
        else:
            self.cursor.execute(
                f"SELECT {col_sql} FROM results WHERE batch_id = ? ORDER BY id ASC",
                (batch_id,),
            )
        return [dict(zip(cols, row)) for row in self.cursor.fetchall()]

    def get_batches_summary(self):
        self.cursor.execute(
            """
            SELECT
                batch_id,
                MAX(assignment_title) AS assignment_title,
                MAX(graded_at) AS graded_at,
                COUNT(DISTINCT CASE WHEN submission_id != '' THEN submission_id ELSE student_name || '|' || registration_number END) AS submission_count,
                MAX(id) AS latest_id
            FROM results
            GROUP BY batch_id
            ORDER BY latest_id DESC
            """
        )
        rows = self.cursor.fetchall()
        return [
            {
                "batch_id": r[0],
                "assignment_title": r[1] or "Saved Batch",
                "graded_at": r[2] or "",
                "submission_count": r[3],
            }
            for r in rows
        ]

    def get_batch_ids(self):
        self.cursor.execute(
            """
            SELECT batch_id
            FROM results
            GROUP BY batch_id
            ORDER BY MAX(id) DESC
            """
        )
        return [row[0] for row in self.cursor.fetchall()]

    def update_student_identity(self, submission_id, student_name, registration_number):
        if not submission_id:
            return
        self.cursor.execute(
            """
            UPDATE results
            SET student_name = ?, registration_number = ?
            WHERE submission_id = ?
            """,
            (student_name.strip(), registration_number.strip(), submission_id),
        )
        self.connection.commit()

    def clear_results(self):
        self.cursor.execute("DELETE FROM results")
        self.connection.commit()

    def close(self):
        self.connection.close()
