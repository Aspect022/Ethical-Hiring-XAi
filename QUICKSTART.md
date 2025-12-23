# Quick Start Guide

This guide will help you get the Ethical-Hiring-XAi project up and running in minutes.

## 🚀 5-Minute Setup

### Step 1: Clone the Repository
```bash
git clone https://github.com/Aspect022/Ethical-Hiring-XAi.git
cd Ethical-Hiring-XAi
```

### Step 2: Install Dependencies
```bash
# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install required packages
pip install -r requirements.txt
```

### Step 3: Run the Implementation
```bash
cd Notebooks
python ML-RP-2.0.py
```

That's it! The full pipeline will run and generate results in the `outputs/` directory.

## ⏱️ What to Expect

**Runtime**: 15-30 minutes depending on your hardware

**Progress Output**:
```
================================================================================
COMPLETE ML FAIRNESS RESEARCH IMPLEMENTATION V2.0
All Models + Multiple Fair Variants + Enhanced Analysis
================================================================================

✅ STEP 1: Loading and preparing data...
   Dataset shape: (30162, 15)
   Target distribution: {0: 22654, 1: 7508}
   ✓ Data loaded successfully

✅ STEP 2: Splitting data...
   Train size: (24129, 14)
   Test size: (6033, 14)
   ✓ Data split successfully

[... continues through all steps ...]
```

## 📂 Generated Outputs

After completion, check the `Notebooks/outputs/` directory:

```
outputs/
├── tables/                          # CSV files with numerical results
│   ├── table1_performance_summary.csv
│   ├── table2_fairness_metrics.csv
│   ├── table3_xai_metrics.csv
│   ├── table6_human_simulation.csv
│   └── ... (more tables)
│
├── visualizations/                  # PNG charts and plots
│   ├── performance_comparison.png
│   ├── fairness_metrics.png
│   ├── shap_summary.png
│   └── ... (more visualizations)
│
└── RESEARCH_SUMMARY_REPORT.txt     # Comprehensive text summary
```

## 🔍 Exploring Results

### View Summary Report
```bash
cat outputs/RESEARCH_SUMMARY_REPORT.txt
```

### Open Results in Python
```python
import pandas as pd

# Load performance metrics
perf = pd.read_csv('outputs/tables/table1_performance_summary.csv')
print(perf)

# Load fairness metrics
fairness = pd.read_csv('outputs/tables/table2_fairness_metrics.csv')
print(fairness)
```

### View Visualizations
Navigate to `outputs/visualizations/` and open the PNG files to see:
- Model performance comparisons
- Fairness metric distributions
- SHAP feature importance
- Human simulation results

## 🎯 Key Results to Look For

1. **Best Accuracy Model**: Look for XGBoost in `table1_performance_summary.csv`
   - Expected: ~87.5% accuracy

2. **Fairest Model**: Check Disparate Impact in `table2_fairness_metrics.csv`
   - Look for Fair LR (Demographic Parity)
   - Expected: DI ≥ 0.80

3. **XAI Impact**: Review `table6_human_simulation.csv`
   - Compare "Human Only" vs "Human + AI + XAI"
   - Expected: ~44% accuracy improvement

## 📊 Using Jupyter Notebook (Alternative)

If you prefer interactive execution:

```bash
cd Notebooks
jupyter notebook ML_RP_Implementation.ipynb
```

Or use the alternative version:
```bash
jupyter notebook ver-2.0.ipynb
```

Run cells sequentially to see step-by-step progress.

## 🔧 Troubleshooting

### Issue: Module not found
```
ModuleNotFoundError: No module named 'fairlearn'
```
**Solution**: Make sure you installed all dependencies:
```bash
pip install -r requirements.txt
```

### Issue: Out of memory
```
MemoryError: Unable to allocate array
```
**Solution**: 
- Close other applications
- Reduce dataset size in the code (for testing)
- Use a machine with at least 8GB RAM

### Issue: SHAP takes too long
```
SHAP computation is slow...
```
**Solution**: This is normal for complex models. SHAP analysis can take 5-10 minutes depending on your CPU.

### Issue: Data file not found
```
FileNotFoundError: adult.data
```
**Solution**: Make sure you're in the `Notebooks/` directory when running:
```bash
cd Notebooks
python ML-RP-2.0.py
```

## 🎓 Next Steps

1. **Read the Full Documentation**: See [README.md](../README.md) for detailed methodology
2. **Explore the Code**: Open `ML-RP-2.0.py` to understand the implementation
3. **Modify Parameters**: Try changing model hyperparameters or fairness constraints
4. **Contribute**: See [CONTRIBUTING.md](../CONTRIBUTING.md) if you want to contribute

## 📚 Understanding the Pipeline

The implementation follows these steps:

1. **Load Data** - UCI Adult Dataset (Census Income)
2. **Preprocess** - Handle missing values, encode categorical features
3. **Split Data** - Train/test split (80/20)
4. **Train Baseline Models** - 7 different ML algorithms
5. **Train Fair Models** - Apply fairness constraints
6. **XAI Analysis** - Generate SHAP and LIME explanations
7. **Human Simulation** - Test Human+AI collaboration
8. **Generate Reports** - Create tables, visualizations, and summary

## 💡 Quick Tips

- **First Run**: Let the full pipeline complete to generate baseline results
- **Subsequent Runs**: Modify specific sections based on your needs
- **Memory**: Close other applications if you have limited RAM
- **Time**: Consider running overnight if you have a slower machine
- **Outputs**: Results are overwritten on each run, so backup important findings

## 📞 Need Help?

- **General Questions**: Open a [Discussion](https://github.com/Aspect022/Ethical-Hiring-XAi/discussions)
- **Bug Reports**: Create an [Issue](https://github.com/Aspect022/Ethical-Hiring-XAi/issues)
- **Documentation**: See the full [README.md](../README.md)

---

**Happy Experimenting!** 🎉

If you use this work in your research, please cite it appropriately. See [CITATION.cff](../CITATION.cff) for details.
