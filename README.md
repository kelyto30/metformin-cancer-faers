# Metformin and Cancer FAERS Pharmacovigilance Analysis

## Study Title
Cancer-Associated Adverse Event Reporting with Metformin Versus Other Antidiabetic Agents: A Pharmacovigilance Analysis of the FDA Adverse Event Reporting System (FAERS)

## Data Source
FDA FAERS Database Q1 2023 to Q4 2024
Download: https://fis.fda.gov/extensions/FPD-QDE-FAERS/FPD-QDE-FAERS.html

## Requirements
pip install pandas numpy scipy matplotlib seaborn

## Usage
1. Download FAERS ASCII quarterly files Q1 2023 to Q4 2024
2. Unzip into faers_data/faers_ascii_YYYYQN/ASCII/
3. Update DATA_PATH in the script
4. Run: python metformin_cancer_faers_analysis.py

## Output
Tables 1 to 4 printed to console
Figure 1 Forest plot
Figure 2 Bubble signal map
Figure 3 Quarterly trend plot
Figure 4 Drug comparison chart

## License
MIT License

## Citation
Citation will be added upon publication
