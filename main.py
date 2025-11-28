import subprocess
import sys
from pathlib import Path


# =============================================================================
#
# Main Execution Script for Plastic Classification Project
#
# This script serves as the primary entry point for the project.
# It sequentially runs the training and evaluation pipelines for both models.
#
# Execution Order:
# 1. Run model1.py (Clean Plastics)
# 2. Run model2.py (Oily Plastics)
#
# To run the entire project, simply execute this script from your terminal:
# >> python main.py
#
# =============================================================================

def run_script(script_name: str):
    """
    Checks if a script exists and runs it using the same Python interpreter.

    Args:
        script_name (str): The name of the Python script to run.

    Returns:
        bool: True if the script ran successfully, False otherwise.
    """
    script_path = Path(script_name)
    if not script_path.exists():
        print(f"Error: Script '{script_name}' not found. Skipping.")
        return False

    print("-" * 70)
    print(f"Executing script: {script_name}")
    print("-" * 70)

    try:
        # Use sys.executable to ensure the same Python environment is used.
        # This avoids issues with different versions or virtual environments.
        result = subprocess.run(
            [sys.executable, script_name],
            check=True,  # Raise an exception if the script returns a non-zero exit code
            text=True  # Capture output as text
        )
        print(f"\nSuccessfully finished executing {script_name}.")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\nAn error occurred while running {script_name}.")
        print(f"Return code: {e.returncode}")
        print("Please check the output above for error details.")
        return False
    except FileNotFoundError:
        print(f"Error: Could not find the command '{sys.executable}'. "
              f"Please ensure Python is correctly installed and in your PATH.")
        return False


def main():
    """
    Main function to run all model pipelines in sequence.
    """
    print("=" * 70)
    print("Starting the full project pipeline...")
    print("=" * 70)

    # --- Run Model 1 ---
    # The `and` operator provides a simple way to stop if the first script fails.
    if run_script("model1.py"):
        # --- Run Model 2 ---
        run_script("model2.py")

    print("\n" + "=" * 70)
    print("Project pipeline has finished.")
    print("=" * 70)


if __name__ == "__main__":
    main()