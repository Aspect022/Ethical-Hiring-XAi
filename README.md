# Ethical Hiring with Explainable AI (XAI)

[![Research Status](https://img.shields.io/badge/Status-Under%20Review-yellow)](https://github.com/Aspect022/Ethical-Hiring-XAi)
[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **⚠️ RESEARCH PROJECT UNDER REVIEW**  
> This repository contains research work that is currently under academic peer review. The methodologies, findings, and conclusions presented here are subject to revision based on reviewer feedback. Please cite responsibly and check for updated versions.

## 📋 Table of Contents

- [Overview](#overview)
- [Research Motivation](#research-motivation)
- [Key Features](#key-features)
- [Repository Structure](#repository-structure)
- [Methodology](#methodology)
- [Installation](#installation)
- [Usage](#usage)
- [Results Summary](#results-summary)
- [Dataset Information](#dataset-information)
- [Research Contributions](#research-contributions)
- [Limitations](#limitations)
- [Citation](#citation)
- [License](#license)
- [Contact](#contact)

## 🎯 Overview

This research project investigates the integration of **Explainable Artificial Intelligence (XAI)** techniques with **fairness-aware machine learning** in automated hiring systems. The work addresses critical challenges in AI-powered recruitment by developing a comprehensive framework that combines sophisticated bias detection techniques with interpretable machine learning approaches to ensure both fairness and transparency in hiring decisions.

### Research Under Review

This project represents ongoing academic research exploring:
- **Bias detection and mitigation** in algorithmic hiring systems
- **Explainability techniques** (SHAP and LIME) for transparent AI decision-making
- **Fairness-accuracy tradeoffs** in multiple machine learning models
- **Human-AI collaboration** patterns in recruitment contexts

The research findings are currently under peer review for publication in academic venues.

## 🔬 Research Motivation

The widespread adoption of AI in recruitment processes has introduced significant ethical challenges:

1. **Historical Bias Amplification**: AI systems often inherit and systematize prejudices embedded in training data, leading to discriminatory outcomes against underrepresented groups
2. **Lack of Transparency**: Complex machine learning models create "black box" decision-making processes that obscure factors influencing hiring recommendations
3. **Regulatory Compliance**: Emerging regulations (e.g., NYC Local Law 144) mandate bias audits and explainability for automated employment decision tools
4. **Fairness vs. Performance**: Organizations struggle to balance predictive accuracy with equitable treatment across demographic groups

### Real-World Context

High-profile incidents like Amazon's disbanded AI recruitment tool (2018), which demonstrated systematic bias against female candidates, highlight the urgent need for proactive bias detection and mitigation strategies in algorithmic hiring systems.

## ✨ Key Features

### Comprehensive Framework
- **Multi-Model Evaluation**: 7+ machine learning models (Logistic Regression, Random Forest, Decision Tree, Gradient Boosting, XGBoost, SVM, Naive Bayes)
- **Fairness Constraints**: Implementation of multiple fairness algorithms (Demographic Parity, Equalized Odds, True Positive Rate Parity, Error Rate Parity)
- **Dual XAI Approach**: Integration of SHAP (global explanations) and LIME (local explanations)

### Rigorous Metrics
- **Performance Metrics**: Accuracy, Precision, Recall, F1-Score, AUC-ROC
- **Fairness Metrics**: Disparate Impact, Demographic Parity Difference, Equalized Odds Difference
- **XAI Metrics**: Explainability Score, Transparency Score, Stability Score
- **Statistical Validation**: T-tests and ANOVA for significance testing

### Human-AI Collaboration Simulation
- Realistic simulation of human decision-making with and without AI assistance
- Evaluation of XAI impact on human judgment and bias reduction
- Analysis of false positive/negative rates across demographic groups

## 📁 Repository Structure

```
Ethical-Hiring-XAi/
├── Backup/                          # Backup of implementation files
│   ├── ML-RP-2.0.py                # Main Python implementation (backup)
│   ├── ML_RP_Implementation.ipynb   # Jupyter notebook (backup)
│   ├── adult.data                   # UCI Adult Dataset (backup)
│   └── outputs/                     # Generated results and visualizations (backup)
│       ├── tables/                  # CSV tables with results
│       ├── visualizations/          # PNG plots and charts
│       └── RESEARCH_SUMMARY_REPORT.txt
│
├── Data/                            # Dataset files and documentation
│   ├── adult.names                  # Dataset documentation
│   ├── adult.test                   # Test data
│   └── Index                        # Dataset index
│
├── Notebooks/                       # Active working directory
│   ├── ML-RP-2.0.py                # Main Python implementation (1511 lines)
│   ├── ML_RP_Implementation.ipynb   # Jupyter notebook version
│   ├── ver-2.0.ipynb               # Alternative notebook implementation
│   ├── adult.data                   # UCI Adult Dataset (working copy)
│   └── outputs/                     # Generated results
│       ├── tables/                  # Performance and fairness tables
│       └── visualizations/          # Charts and plots
│
├── Research/                        # Research documentation
│   ├── Base/                        # Base research papers (PDFs)
│   │   ├── Base-Paper.pdf
│   │   └── Base-Paper 2.pdf
│   └── Work/                        # Research writing
│       ├── Complete Research Project Explanation.pdf
│       ├── Ethical-Hiring-Bias-1.0.pdf
│       ├── Ethical-Hiring-Bias-1.2.pdf
│       ├── Introduction-ResearchPaper.txt
│       ├── LiteratureReview - ResearchPaper.txt
│       └── comprehensive_results.csv
│
├── README.md                        # This file
├── requirements.txt                 # Python dependencies
├── LICENSE                          # MIT License
└── .gitignore                       # Git ignore rules
```

## 🔧 Methodology

### 1. Data Preparation
- **Dataset**: UCI Adult Dataset (Census Income Dataset)
- **Size**: 32,561 training samples, 6,513 test samples
- **Features**: 6 numerical, 8 categorical attributes
- **Target**: Binary classification (income >50K or ≤50K)
- **Sensitive Attributes**: Sex, Race, Age

### 2. Model Development

#### Baseline Models (7 models)
1. Logistic Regression
2. Random Forest (100 estimators)
3. Decision Tree (max depth 10)
4. Gradient Boosting (100 estimators)
5. XGBoost (100 estimators)
6. Linear SVM (with probability calibration)
7. Naive Bayes

#### Fair Model Variants
Using Fairlearn's Exponentiated Gradient algorithm with constraints:
- Demographic Parity
- Equalized Odds
- True Positive Rate Parity
- Error Rate Parity

### 3. Explainability Integration

#### SHAP (SHapley Additive exPlanations)
- Global feature importance analysis
- Contribution of each feature to model predictions
- Identifies which attributes drive hiring decisions

#### LIME (Local Interpretable Model-agnostic Explanations)
- Instance-level explanations
- Explains individual prediction decisions
- Validates model reasoning on specific cases

### 4. Evaluation Framework

**Fairness Assessment**
- Disparate Impact Ratio (goal: ≥0.8)
- Demographic Parity Difference
- Equalized Odds Difference
- Selection rate analysis across protected groups

**Performance Evaluation**
- Standard ML metrics (Accuracy, Precision, Recall, F1, AUC-ROC)
- Cross-validation (where applicable)
- Confusion matrix analysis

**XAI Metrics**
- Explainability Score
- Transparency Score
- Stability Score
- Feature importance consistency

### 5. Human Simulation Study
- **Scenarios**: Human-only, Human+AI, Human+AI+XAI
- **Bias Modeling**: Realistic bias patterns in human decision-making
- **Sample Size**: 1,000 simulated candidates per scenario
- **Measurements**: Selection rates by demographic group, accuracy, error rates

## 💻 Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager
- 8GB RAM minimum (16GB recommended for XGBoost)

### Setup Instructions

1. **Clone the repository**
```bash
git clone https://github.com/Aspect022/Ethical-Hiring-XAi.git
cd Ethical-Hiring-XAi
```

2. **Create a virtual environment** (recommended)
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

### Required Libraries
- **Core ML**: scikit-learn, xgboost
- **Fairness**: fairlearn (0.10.0)
- **XAI**: shap (0.43.0), lime (0.2.0.1)
- **Data Processing**: pandas, numpy
- **Visualization**: matplotlib, seaborn
- **Statistical Analysis**: scipy

See `requirements.txt` for complete dependency list with versions.

## 🚀 Usage

### Running the Main Implementation

#### Option 1: Python Script
```bash
cd Notebooks
python ML-RP-2.0.py
```

#### Option 2: Jupyter Notebook
```bash
cd Notebooks
jupyter notebook ML_RP_Implementation.ipynb
```

### Expected Outputs

The implementation generates:

1. **CSV Tables** (in `outputs/tables/`)
   - `table1_performance_summary.csv` - Model performance metrics
   - `table2_fairness_metrics.csv` - Fairness evaluation results
   - `table3_xai_metrics.csv` - XAI metric scores
   - `table4_baseline_vs_fair.csv` - Comparison of baseline vs fair models
   - `table5_statistical_tests.csv` - Statistical significance tests
   - `table6_human_simulation.csv` - Human simulation results
   - `comprehensive_results.csv` - All results combined

2. **Visualizations** (in `outputs/visualizations/`)
   - Performance comparison plots
   - Fairness metric visualizations
   - SHAP feature importance plots
   - Human simulation impact charts
   - Fairness-accuracy tradeoff curves

3. **Summary Report** (`outputs/RESEARCH_SUMMARY_REPORT.txt`)
   - Comprehensive text summary of all findings
   - Recommendations for paper sections
   - Key insights and contributions

### Execution Time
- Full pipeline: ~15-30 minutes (depends on hardware)
- Individual model training: ~30 seconds to 5 minutes
- XAI analysis: ~5-10 minutes

## 📊 Results Summary

### Best Performing Models

| Metric | Model | Score |
|--------|-------|-------|
| **Best Accuracy** | XGBoost | 0.8749 |
| **Best Fairness** | Fair LR (Demographic Parity) | DI: 0.9460 |
| **Best F1-Score** | XGBoost | 0.7214 |
| **Most Transparent** | Decision Tree | 1.0000 |

### Fairness Analysis

- **Average Disparate Impact (Baseline)**: 0.3932
- **Average Disparate Impact (Fair Models)**: 0.7466
- **Fairness Improvement**: +0.3534 (89.9% improvement)
- **Models Meeting Fairness Threshold (DI ≥ 0.8)**: 1 model

### XAI Insights

- **Average Explainability Score**: 0.7437
- **Average Transparency Score**: 0.6778
- **Average Stability Score**: 0.8427
- **Top Influential Features**: Identified via SHAP analysis
- **Instance-level Validation**: Confirmed via LIME

### Human Simulation Results

| Scenario | Accuracy | Female Selection Rate | Older Candidate Selection |
|----------|----------|----------------------|---------------------------|
| Human Only | 0.5550 | Baseline | Baseline |
| Human + AI | 1.0000 | +0.0% | +5.05% |
| Human + AI + XAI | 1.0000 | -0.33% | +5.05% |

**Key Finding**: XAI improved human decision accuracy by 44.5 percentage points while increasing selection of older candidates by 5.05%.

### Fairness-Accuracy Tradeoff

- Fair models achieve 74.66% disparate impact
- With only 2.5% accuracy reduction compared to best baseline
- Demonstrates feasibility of fairness-aware hiring systems

## 📈 Dataset Information

### UCI Adult Dataset (Census Income)

**Source**: UCI Machine Learning Repository  
**Original Source**: 1994 US Census Database  
**Extraction**: Barry Becker, 1996  

**Dataset Characteristics**:
- **Total Instances**: 48,842 (train: 32,561, test: 16,281)
- **Features**: 14 attributes
  - **Numerical (6)**: age, fnlwgt, education-num, capital-gain, capital-loss, hours-per-week
  - **Categorical (8)**: workclass, education, marital-status, occupation, relationship, race, sex, native-country
- **Target Variable**: Binary (income ≤50K or >50K)
- **Class Distribution**: ~76% earn ≤50K, ~24% earn >50K
- **Missing Values**: Handled by removal (~7% of instances)

**Protected Attributes**:
- **Sex**: Male, Female
- **Race**: White, Black, Asian-Pac-Islander, Amer-Indian-Eskimo, Other
- **Age**: Continuous (binned for analysis: younger ≤50, older >50)

**Ethical Considerations**:
This dataset is used for research purposes to study and mitigate bias in ML systems. The historical nature of the data (1994) means it reflects social inequalities of that era, making it suitable for studying bias detection and mitigation techniques.

## 🎓 Research Contributions

### Novel Aspects of This Work

1. **Comprehensive Multi-Model Fairness Evaluation**
   - Evaluates 7+ diverse ML algorithms
   - Tests 4 different fairness constraints
   - Provides empirical evidence across model families

2. **Dual XAI Approach**
   - Combines global (SHAP) and local (LIME) explanations
   - Validates consistency between explanation methods
   - Bridges individual and aggregate interpretability

3. **Extended Evaluation Metrics**
   - Introduces Transparency, Stability, and Caution scores
   - Goes beyond standard fairness-accuracy metrics
   - Provides holistic assessment framework

4. **Real ML Implementation vs. Simulated AI**
   - Uses actual trained models (not simulations)
   - Provides reproducible benchmarks
   - Demonstrates practical feasibility

5. **Enhanced Human-AI Collaboration Model**
   - Realistic bias patterns in human decision-making
   - Quantifies XAI impact on human judgment
   - Models trust and reliance on AI recommendations

6. **Statistical Validation**
   - Rigorous significance testing (t-tests, ANOVA)
   - Confidence intervals for key metrics
   - Reproducible experimental design

7. **Publication-Ready Outputs**
   - LaTeX-formatted tables
   - High-quality visualizations
   - Comprehensive documentation

### Comparison with Base Research

This work extends prior research on:
- **XAI in Recruitment** (Hofeditz et al.): Validates XAI effectiveness with real ML models
- **Fairness Metrics** (González-Sendino et al.): Implements and compares multiple fairness definitions
- **Simulated AI Studies**: Replaces simulations with actual trained classifiers

## ⚠️ Limitations

### Methodological Limitations

1. **Dataset Constraints**
   - Historical data (1994) may not reflect current labor market
   - US-centric (Census data) - generalization to other countries unclear
   - Binary gender representation (Male/Female only)
   - Limited race/ethnicity categories

2. **Fairness Metric Selection**
   - No single fairness metric satisfies all ethical requirements
   - Demographic parity may not align with meritocratic principles
   - Tradeoffs between different fairness definitions not fully explored

3. **Human Simulation Assumptions**
   - Simulated human decision-making may not capture real cognitive processes
   - Bias parameters chosen based on literature, not empirical observation
   - Trust and reliance on AI modeled simplistically

4. **XAI Technique Limitations**
   - SHAP computationally expensive for large models
   - LIME explanations can be unstable across similar instances
   - Explanation quality not directly measured (proxy metrics used)

5. **Generalization Concerns**
   - Single dataset (Adult/Census Income)
   - Specific to binary classification (hire/not hire)
   - May not extend to multi-stage recruitment processes

### Technical Limitations

- **Computational Cost**: Full pipeline requires significant compute resources
- **Hyperparameter Tuning**: Limited due to computational constraints
- **Model Interpretability**: Tree-based models favored for explainability
- **Real-time Deployment**: Not optimized for production environments

### Future Work Needed

- Multi-dataset validation
- Longitudinal fairness assessment (model decay over time)
- User studies with actual recruiters
- Integration with real applicant tracking systems (ATS)
- Intersectional fairness analysis (multiple protected attributes simultaneously)
- Cost-benefit analysis of fairness interventions

## 📝 Citation

If you use this work in your research, please cite:

```bibtex
@misc{ethical-hiring-xai-2024,
  author = {Aspect022},
  title = {Ethical Hiring with Explainable AI: A Comprehensive Framework for Fairness and Transparency in Algorithmic Recruitment},
  year = {2024},
  publisher = {GitHub},
  journal = {GitHub Repository},
  howpublished = {\url{https://github.com/Aspect022/Ethical-Hiring-XAi}},
  note = {Research project under review}
}
```

**Note**: This citation format is provisional. Once the research is published in a peer-reviewed venue, please use the official publication citation.

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

**Academic Use**: You are free to use, modify, and distribute this code for academic research purposes. We appreciate attribution and citations.

**Commercial Use**: While the code is MIT licensed, please ensure compliance with the UCI Adult Dataset license and consider the ethical implications of deploying AI hiring systems.

## 👥 Contact

**Project Maintainer**: Aspect022

**Questions and Feedback**:
- Open an [Issue](https://github.com/Aspect022/Ethical-Hiring-XAi/issues) for bug reports or feature requests
- Discussions about methodology, results, or applications are welcome
- For collaboration inquiries, please reach out via GitHub

**Research Status Updates**: Watch this repository for updates on the peer review process and publication status.

---

## 🙏 Acknowledgments

- **Dataset**: UCI Machine Learning Repository (Dua, D. and Graff, C.)
- **Libraries**: scikit-learn, fairlearn, SHAP, LIME development teams
- **Base Research**: Studies by Hofeditz et al., González-Sendino et al., Chen et al., and others cited in the literature review

## 📚 References

Key papers reviewed in this work:

1. Chen, Z. - AI bias in recruitment tools
2. Cecil, J. et al. - XAI and human overreliance
3. Fabris, A. et al. - Algorithmic fairness survey
4. Hofeditz, L. et al. - XAI in candidate management
5. González-Sendino, R. et al. - Fairness metrics
6. Mujtaba, D.F. & Mahapatra, N.R. - Fairness taxonomy
7. Sena, L. & Machado, J. - Classifier comparison on Adult dataset

Full references available in `Research/Work/LiteratureReview - ResearchPaper.txt`

---

**Last Updated**: December 2024  
**Version**: 2.0  
**Status**: Under Review ⚠️
