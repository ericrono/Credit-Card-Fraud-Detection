"""
Verify the comprehensive notebook structure
"""

import json

# Load notebook
with open('notebooks/01_comprehensive_fraud_detection.ipynb', 'r') as f:
    notebook = json.load(f)

print("="*70)
print("NOTEBOOK VERIFICATION")
print("="*70)

# Basic stats
total_cells = len(notebook['cells'])
markdown_cells = sum(1 for cell in notebook['cells'] if cell['cell_type'] == 'markdown')
code_cells = sum(1 for cell in notebook['cells'] if cell['cell_type'] == 'code')

print(f"\n✅ Notebook Structure:")
print(f"   Total Cells: {total_cells}")
print(f"   Markdown Cells: {markdown_cells}")
print(f"   Code Cells: {code_cells}")

# Check sections
print(f"\n✅ Sections Found:")
section_count = 0
for i, cell in enumerate(notebook['cells']):
    if cell['cell_type'] == 'markdown':
        content = ''.join(cell['source'])
        if content.startswith('<a id='):
            section_count += 1
            # Extract section title
            lines = content.split('\n')
            for line in lines:
                if line.startswith('##'):
                    print(f"   {section_count}. {line.replace('##', '').strip()}")
                    break

print(f"\n✅ Total Sections: {section_count}")

# Verify it's a valid notebook
print(f"\n✅ Notebook Format:")
print(f"   nbformat: {notebook.get('nbformat', 'N/A')}")
print(f"   nbformat_minor: {notebook.get('nbformat_minor', 'N/A')}")

# Check for key sections
key_sections = [
    'Introduction', 'Dataset', 'Technical Approach', 'Environment Setup',
    'Exploratory Data Analysis', 'Preprocessing', 'Feature Engineering',
    'Class Imbalance', 'Model Development', 'Evaluation', 
    'Feature Importance', 'Business Insights', 'Deployment', 'Conclusion'
]

print(f"\n✅ Key Sections Present:")
notebook_text = json.dumps(notebook).lower()
for section in key_sections:
    if section.lower() in notebook_text:
        print(f"   ✓ {section}")
    else:
        print(f"   ✗ {section} (missing)")

print("\n" + "="*70)
print("VERIFICATION COMPLETE")
print("="*70)

print("\n📝 HOW TO OPEN THE NOTEBOOK:")
print("   1. Open terminal/command prompt")
print("   2. Navigate to project directory")
print("   3. Run: jupyter notebook")
print("   4. In browser, navigate to notebooks/")
print("   5. Click: 01_comprehensive_fraud_detection.ipynb")
print("\n   OR use JupyterLab:")
print("   jupyter lab notebooks/01_comprehensive_fraud_detection.ipynb")

print("\n⚠️  NOTE: The notebook appears as raw JSON in text editors.")
print("   You MUST open it in Jupyter to see it rendered properly!")
