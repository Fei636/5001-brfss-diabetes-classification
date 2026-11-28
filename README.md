# 5001-brfss-diabetes-classification
SDSC5001 group project code for BRFSS 2025 diabetes classification.

## 📊 Data Source & Overview
The dataset is sourced from the **CDC Behavioral Risk Factor Surveillance System (BRFSS) 2025** public file.
- **Raw data**: 356,158 rows × 283 columns.
- **Analytic sample (after cleaning)**: 201,093 rows × 23 columns (21 features + 2 response variables). 
  *Note: We applied complete-case exclusion (no imputation), retaining 56.5% of the raw data.*
- **Target Distribution**: Binary positive rate is 18.39% (36,981 positive / 164,112 negative).
- **BMI Statistics**: Mean ± SD = 28.82 ± 6.50.

## 📁 Repository Structure
- `run_analysis_en.py`: Main Python analysis script.
- `requirements.txt`: Required Python packages.
- `.gitignore`: Git ignore rules.

## 🛠️ How to Run
1. Install required packages:
   `pip install -r requirements.txt`
2. Place `brfss2025_diabetes_health_indicators.csv` in the root directory (This CSV file is not uploaded to GitHub due to size and licensing).
3. Run the script:
   `python run_analysis_en.py`

*Note: All outputs (figures and tables) will be generated automatically in the `results` directory.*
