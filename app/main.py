import os
import subprocess
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)


def generate_cli_report():
    from modules.database import Database
    from modules.report_generator import ReportGenerator

    os.makedirs("data/reports", exist_ok=True)
    database = Database()
    results = database.get_results()
    database.close()

    report_generator = ReportGenerator()
    report_generator.generate_report(results, "data/reports/grading_report.pdf")
    print("PDF report generated successfully!")
    print("Location: data/reports/grading_report.pdf")


def launch_dashboard():
    dashboard_path = os.path.join(PROJECT_ROOT, "app", "dashboard.py")
    subprocess.run([sys.executable, "-m", "streamlit", "run", dashboard_path], check=False)


if __name__ == "__main__":
    if "--report-only" in sys.argv:
        generate_cli_report()
    else:
        launch_dashboard()
