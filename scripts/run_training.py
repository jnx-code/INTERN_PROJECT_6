"""
scripts/run_training.py
Convenience wrapper — run from project root.
Usage: python scripts/run_training.py
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from scripts.generate_data import generate_house_prices, generate_supermarket_sales
from ml_pipeline.training.train import main as train_main
from ml_pipeline.evaluation.evaluator import full_evaluation_report

if __name__ == "__main__":
    print("Step 1/3 — Generating datasets …")
    generate_house_prices()
    generate_supermarket_sales()

    print("\nStep 2/3 — Training models …")
    summary = train_main()

    print("\nStep 3/3 — Running evaluation …")
    full_evaluation_report()

    print("\n" + "="*55)
    print("  ✅  TRAINING COMPLETE")
    print(f"  Best model : {summary['best_model']}")
    print(f"  Test R²    : {summary['test_r2']}")
    print(f"  Test MAE   : ₹{summary['test_mae']:,}")
    print("="*55)
    print("\nNext steps:")
    print("  API:       uvicorn backend.api.main:app --reload")
    print("  Dashboard: streamlit run frontend/dashboard.py")
    print("  Docker:    docker-compose up --build")
