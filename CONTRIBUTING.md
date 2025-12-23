# Contributing to Ethical Hiring with Explainable AI

Thank you for your interest in contributing to this research project! This document provides guidelines for contributing to the Ethical-Hiring-XAi repository.

## 🚨 Project Status

**This is a research project currently under peer review.** While we welcome contributions, please note that major methodological changes may need to wait until after the review process is complete.

## 📋 Table of Contents

- [How Can I Contribute?](#how-can-i-contribute)
- [Getting Started](#getting-started)
- [Development Setup](#development-setup)
- [Code Style Guidelines](#code-style-guidelines)
- [Submitting Changes](#submitting-changes)
- [Research Ethics](#research-ethics)

## 🤝 How Can I Contribute?

### Current Opportunities

While the core research is under review, you can contribute in the following ways:

#### 1. Documentation
- Improve code comments and docstrings
- Fix typos or clarify explanations in README
- Add examples or tutorials
- Translate documentation to other languages

#### 2. Code Quality
- Add unit tests for existing functions
- Improve error handling
- Optimize performance (without changing results)
- Fix bugs that don't affect research findings

#### 3. Extensions (for post-review)
- Implement additional fairness metrics
- Add support for new datasets
- Create visualization improvements
- Develop web interface or dashboard

#### 4. Validation
- Reproduce results on your machine
- Report discrepancies or issues
- Suggest improvements to experimental design
- Identify edge cases or limitations

### What to Avoid

❌ **Do NOT**:
- Change core algorithms or methodologies (until after review)
- Modify fairness metric calculations
- Alter dataset preprocessing in ways that affect results
- Remove or change statistical tests
- Introduce breaking changes to the main implementation

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- Git
- Basic understanding of machine learning and fairness concepts
- Familiarity with scikit-learn, pandas, and numpy

### Setting Up Development Environment

1. **Fork the repository**
   ```bash
   # Click "Fork" on GitHub, then clone your fork
   git clone https://github.com/YOUR_USERNAME/Ethical-Hiring-XAi.git
   cd Ethical-Hiring-XAi
   ```

2. **Create a branch**
   ```bash
   git checkout -b feature/your-feature-name
   # or
   git checkout -b fix/your-bug-fix
   ```

3. **Set up Python environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

4. **Verify installation**
   ```bash
   cd Notebooks
   python -c "import sklearn, fairlearn, shap, lime; print('All imports successful')"
   ```

## 🛠️ Development Setup

### Running Tests (if applicable)

```bash
# Install development dependencies
pip install pytest black flake8

# Run tests (when test suite exists)
pytest tests/

# Check code style
black --check .
flake8 .
```

### Testing Your Changes

Before submitting:

1. **Run the main implementation**
   ```bash
   cd Notebooks
   python ML-RP-2.0.py
   ```

2. **Verify outputs**
   - Check that `outputs/tables/` contains expected CSVs
   - Verify `outputs/visualizations/` has generated plots
   - Review `outputs/RESEARCH_SUMMARY_REPORT.txt` for anomalies

3. **Compare with baseline**
   - Results should match documented benchmarks (within floating-point tolerance)
   - Report any unexpected changes

## 📝 Code Style Guidelines

### Python Code Standards

- **PEP 8**: Follow Python's style guide
- **Line Length**: Max 88 characters (Black default)
- **Naming Conventions**:
  - Functions: `snake_case`
  - Classes: `PascalCase`
  - Constants: `UPPER_SNAKE_CASE`
  - Variables: `descriptive_names` (avoid single letters except in math formulas)

### Documentation Standards

```python
def calculate_fairness_metric(y_true, y_pred, sensitive_feature):
    """
    Calculate disparate impact ratio for binary classification.
    
    Args:
        y_true (array-like): True labels
        y_pred (array-like): Predicted labels
        sensitive_feature (array-like): Protected attribute values
        
    Returns:
        float: Disparate impact ratio (0.0 to 1.0+)
        
    Raises:
        ValueError: If arrays have mismatched lengths
        
    Example:
        >>> di = calculate_fairness_metric(y_test, y_pred, X_test['sex'])
        >>> print(f"Disparate Impact: {di:.4f}")
    """
    # Implementation here
```

### Comments

- Use comments to explain **why**, not **what**
- Document complex algorithms with references
- Add citations for fairness metrics and methods

## 📤 Submitting Changes

### Pull Request Process

1. **Update documentation**
   - Update README if adding features
   - Add docstrings to new functions
   - Include comments for complex logic

2. **Commit messages**
   ```
   # Good commit messages
   Add unit tests for fairness metric calculations
   Fix bug in SHAP explainer initialization
   Improve documentation for human simulation parameters
   
   # Bad commit messages
   Update
   Fix stuff
   Changes
   ```

3. **Create pull request**
   - Use descriptive title
   - Reference related issues
   - Describe changes and motivation
   - Include test results (if applicable)

### Pull Request Template

```markdown
## Description
Brief description of changes

## Type of Change
- [ ] Bug fix
- [ ] New feature
- [ ] Documentation update
- [ ] Code refactoring
- [ ] Performance improvement

## Testing
- [ ] Verified main pipeline still runs
- [ ] Results match baseline benchmarks
- [ ] Added/updated tests (if applicable)

## Checklist
- [ ] Code follows style guidelines
- [ ] Documentation updated
- [ ] No breaking changes (or clearly documented)
- [ ] Commit messages are clear
```

## 🔬 Research Ethics

### Ethical Considerations

When contributing to this project, keep in mind:

1. **Fairness is Context-Dependent**
   - No single fairness metric is universally "correct"
   - Tradeoffs between different fairness definitions are inherent
   - Legal and ethical standards vary by jurisdiction

2. **Dataset Limitations**
   - UCI Adult dataset reflects 1994 US Census data
   - Historical biases are embedded in the data
   - Results may not generalize to other contexts or time periods

3. **Real-World Impact**
   - AI hiring systems affect people's livelihoods
   - Transparency and accountability are paramount
   - Always consider potential harms and unintended consequences

4. **Responsible Disclosure**
   - Report security or privacy issues privately first
   - Do not expose sensitive information in public PRs
   - Consider broader impacts before proposing changes

### Citation and Attribution

- Give credit to original authors and papers
- Cite datasets and methodologies appropriately
- Acknowledge contributions from others
- Reference relevant literature when adding new techniques

## 📧 Contact

### Questions?

- **General Questions**: Open a [Discussion](https://github.com/Aspect022/Ethical-Hiring-XAi/discussions)
- **Bug Reports**: Create an [Issue](https://github.com/Aspect022/Ethical-Hiring-XAi/issues)
- **Feature Requests**: Open an issue with the "enhancement" label
- **Security Issues**: Contact maintainers privately

## 🙏 Recognition

All contributors will be acknowledged in:
- Repository contributors list
- Future publications (for significant contributions)
- Release notes

Thank you for helping make AI hiring systems more fair, transparent, and accountable!

---

**Note**: These guidelines may be updated as the project evolves. Please check back periodically for changes.

**Last Updated**: December 2024
