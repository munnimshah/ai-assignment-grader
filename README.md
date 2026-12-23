# AI Assignment Grading System

Programming for AI · BSAI Semester 3 · Group 3

A teacher enters a marking scheme once and can then review a batch of PDF and Word submissions. The dashboard extracts each answer, proposes a score and identifies reference terms that might be missing. The instructor decides what credit to award.

## Video demo

[**Watch the captioned recording (1 min 41 sec)**](https://ai-grader-group3-demo.sublimeteal257.chatgpt.site/)

The recording follows a five-mark question on responsible citizenship from rubric setup to the PDF report. The dashboard grades two PDF submissions and displays an average of **3.08 out of 5** and a highest score of **3.65 out of 5**.

| Time | What happens |
| --- | --- |
| 0:00 | Create a rubric and enter the question, assignment title and course. |
| 0:46 | Set the maximum to five marks and add a reference answer. |
| 1:08 | Review the saved rubric and upload two PDFs with duplicate filtering enabled. |
| 1:26 | Grade both submissions and review the results. |
| 1:35 | Select **Download PDF Report**. A CSV mark sheet is also available. |

## Quick start

Use Python 3.12 from the project root. On Windows you can double-click `Start_Dashboard.bat`. For a manual setup in PowerShell, run the following commands.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app/main.py
```

On Linux or macOS, create the environment with `python3 -m venv .venv`, then use `.venv/bin/python` in place of the Windows interpreter path.

## Run the synthetic example

With the virtual environment active, run these commands.

```sh
python demo.py
python -m unittest discover -s tests -v
```

The example script generates two synthetic PDFs and one DOCX. It reads the files back, checks the names and responses, grades each answer and writes `demo_output/grades.pdf` and `demo_output/marks.csv`. It does not change the dashboard database.

**Question** — Explain how a queue works.

**Reference** — A queue inserts items at the rear and removes items from the front in first in first out order.

| Input | Answer | NLP / 10 | Model / 10 | Final / 10 |
| --- | --- | ---: | ---: | ---: |
| 01.pdf | Exact reference | 10.00 | 10.00 | 10.00 |
| 02.docx | A queue removes items from the front. | 5.06 | 4.61 | 4.90 |
| 03.pdf | Orchids grow in tropical forests. | 0.00 | 0.00 | 0.00 |

These results used Python 3.12, NumPy 2.3.5 and scikit-learn 1.8.0. Package versions can affect the last digits. To try the same batch in Streamlit, enter the question and reference above, set the maximum to 10, save the rubric, and upload the three generated input files. Choose **Grade Submissions** and check the per-student breakdown before exporting.

## Data and method

- **Input.** PyMuPDF reads embedded PDF text. RapidOCR can process image pages with little text. Python-docx reads Word headers, paragraphs and tables. Heading patterns separate the answers.
- **Scoring.** The NLP module combines concept coverage, sentence alignment, whole-answer TF-IDF cosine similarity, phrase coverage and character overlap. It applies a completeness factor. A gradient boosting regressor uses the same six features.
- **Training data.** The main regressor trains on 610 synthetic feature vectors with formula-based targets. The included 14-row `data/training_data.csv` is an example for a separate Ridge training method. The dashboard does not train on students' marks.
- **Final mark.** For ordinary matches the system combines 65% NLP and 35% model marks, then rounds to two decimals. Empty answers score zero. A cleaned exact match earns full credit.
- **Limits.** Similarity can miss a change in meaning. In the synthetic example, reversing the claim about insertion still earns 9.84/10. Check negation, copied prompts and unfamiliar wording manually. Code is compared as text and is never executed by the grader.

## Project structure and privacy

`app/` contains the Streamlit dashboard and launcher. `modules/` contains extraction, scoring, feedback, database and reporting logic. `tests/` contains ten automated checks. The example script uses fictional identities. Local databases, model caches, uploaded documents and reports are excluded from version control. Run the dashboard locally and keep the data directory private. The model cache is regenerated on a clean first run.
