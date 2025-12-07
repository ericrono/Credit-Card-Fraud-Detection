"""
Master Script to Run the Complete Credit Card Fraud Detection Project
This script orchestrates the entire pipeline from data preprocessing to model training
"""

import os
import sys
import subprocess
import time
from pathlib import Path

def print_header(text):
    """Print formatted header"""
    print("\n" + "="*70)
    print(f"  {text}")
    print("="*70 + "\n")

def print_step(step_num, text):
    """Print step information"""
    print(f"\n{'─'*70}")
    print(f"STEP {step_num}: {text}")
    print(f"{'─'*70}\n")

def check_dependencies():
    """Check if required packages are installed"""
    print_step(1, "Checking Dependencies")
    
    required_packages = [
        'pandas', 'numpy', 'scikit-learn', 'xgboost', 
        'imbalanced-learn', 'joblib', 'matplotlib', 'seaborn'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package.replace('-', '_'))
            print(f"✅ {package} is installed")
        except ImportError:
            print(f"❌ {package} is NOT installed")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\n⚠️  Missing packages: {', '.join(missing_packages)}")
        print("Please run: pip install -r requirements.txt")
        return False
    
    print("\n✅ All dependencies are installed!")
    return True

def check_dataset():
    """Check if dataset exists"""
    print_step(2, "Checking Dataset")
    
    dataset_path = Path("Dataset/credit_card_fraud_dataset.csv")
    
    if dataset_path.exists():
        print(f"✅ Dataset found at: {dataset_path}")
        
        # Check file size
        file_size = dataset_path.stat().st_size / (1024 * 1024)  # MB
        print(f"   File size: {file_size:.2f} MB")
        
        return True
    else:
        print(f"❌ Dataset NOT found at: {dataset_path}")
        print("Please ensure the dataset is in the correct location.")
        return False

def run_preprocessing():
    """Run data preprocessing"""
    print_step(3, "Running Data Preprocessing")
    
    try:
        print("Starting preprocessing pipeline...")
        result = subprocess.run(
            [sys.executable, "src/data_preprocessing.py"],
            capture_output=True,
            text=True,
            timeout=300  # 5 minutes timeout
        )
        
        if result.returncode == 0:
            print("✅ Preprocessing completed successfully!")
            print("\nOutput:")
            print(result.stdout)
            return True
        else:
            print("❌ Preprocessing failed!")
            print("\nError:")
            print(result.stderr)
            return False
            
    except subprocess.TimeoutExpired:
        print("❌ Preprocessing timed out (> 5 minutes)")
        return False
    except Exception as e:
        print(f"❌ Error during preprocessing: {str(e)}")
        return False

def run_model_training():
    """Run model training"""
    print_step(4, "Running Model Training")
    
    try:
        print("Starting model training pipeline...")
        print("This may take several minutes depending on your hardware...")
        
        result = subprocess.run(
            [sys.executable, "src/model_training.py"],
            capture_output=True,
            text=True,
            timeout=600  # 10 minutes timeout
        )
        
        if result.returncode == 0:
            print("✅ Model training completed successfully!")
            print("\nOutput:")
            print(result.stdout)
            return True
        else:
            print("❌ Model training failed!")
            print("\nError:")
            print(result.stderr)
            return False
            
    except subprocess.TimeoutExpired:
        print("❌ Model training timed out (> 10 minutes)")
        return False
    except Exception as e:
        print(f"❌ Error during model training: {str(e)}")
        return False

def check_outputs():
    """Check if all expected outputs were created"""
    print_step(5, "Verifying Outputs")
    
    expected_files = [
        "data/processed/X_train.csv",
        "data/processed/X_test.csv",
        "data/processed/y_train.csv",
        "data/processed/y_test.csv",
        "models/preprocessor.pkl",
        "models/best_model.pkl"
    ]
    
    all_exist = True
    
    for file_path in expected_files:
        path = Path(file_path)
        if path.exists():
            file_size = path.stat().st_size / 1024  # KB
            print(f"✅ {file_path} ({file_size:.2f} KB)")
        else:
            print(f"❌ {file_path} NOT FOUND")
            all_exist = False
    
    return all_exist

def print_next_steps():
    """Print instructions for next steps"""
    print_header("🎉 PROJECT SETUP COMPLETE!")
    
    print("""
Next Steps:

1. 📊 Explore the Data:
   jupyter notebook notebooks/01_eda.ipynb

2. 🚀 Start the API Server:
   cd api
   uvicorn main:app --reload --port 8000
   
   API will be available at: http://localhost:8000
   API Docs: http://localhost:8000/docs

3. 🖥️  Launch the Dashboard:
   streamlit run app/streamlit_app.py
   
   Dashboard will open at: http://localhost:8501

4. 🧪 Test the API:
   curl -X POST "http://localhost:8000/predict" \\
     -H "Content-Type: application/json" \\
     -d '{
       "Amount": 1500.00,
       "MerchantID": 123,
       "TransactionType": "purchase",
       "Location": "New York",
       "TransactionDate": "2024-12-06 14:30:00"
     }'

5. 📚 Read the Documentation:
   - README.md - Project overview
   - QUICKSTART.md - Quick start guide
   - PROJECT_GUIDE.md - Comprehensive guide

Happy Fraud Detecting! 🛡️
    """)

def main():
    """Main execution function"""
    print_header("Credit Card Fraud Detection - Project Setup")
    
    start_time = time.time()
    
    # Step 1: Check dependencies
    if not check_dependencies():
        print("\n❌ Setup failed: Missing dependencies")
        sys.exit(1)
    
    # Step 2: Check dataset
    if not check_dataset():
        print("\n❌ Setup failed: Dataset not found")
        sys.exit(1)
    
    # Step 3: Run preprocessing
    if not run_preprocessing():
        print("\n❌ Setup failed: Preprocessing error")
        sys.exit(1)
    
    # Step 4: Run model training
    if not run_model_training():
        print("\n❌ Setup failed: Model training error")
        sys.exit(1)
    
    # Step 5: Verify outputs
    if not check_outputs():
        print("\n⚠️  Warning: Some output files are missing")
    
    # Calculate total time
    elapsed_time = time.time() - start_time
    minutes = int(elapsed_time // 60)
    seconds = int(elapsed_time % 60)
    
    print(f"\n⏱️  Total time: {minutes} minutes {seconds} seconds")
    
    # Print next steps
    print_next_steps()

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Setup interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ Unexpected error: {str(e)}")
        sys.exit(1)
