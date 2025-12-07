"""
Script to add remaining sections to the comprehensive notebook
Sections 6-14: Preprocessing through Conclusion
"""

import json

# Load existing notebook
with open('notebooks/01_comprehensive_fraud_detection.ipynb', 'r') as f:
    notebook = json.load(f)

def add_markdown_cell(content):
    """Add a markdown cell to the notebook"""
    notebook["cells"].append({
        "cell_type": "markdown",
        "metadata": {},
        "source": content.split('\n')
    })

def add_code_cell(code):
    """Add a code cell to the notebook"""
    notebook["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": code.split('\n')
    })

print("Adding remaining sections to notebook...")

# Section 6: Data Preprocessing
add_markdown_cell("""<a id='6'></a>
## 6. 🔧 Data Preprocessing

Now that we understand our data, let's prepare it for machine learning.""")

add_markdown_cell("""### 6.1 Encode Categorical Features""")

add_code_cell("""print_section_header('DATA PREPROCESSING')

# Initialize label encoders
le_type = LabelEncoder()
le_location = LabelEncoder()

# Encode TransactionType
df['TransactionType_Encoded'] = le_type.fit_transform(df['TransactionType'])
print(f'✅ TransactionType encoded: {dict(zip(le_type.classes_, le_type.transform(le_type.classes_)))}')

# Encode Location
df['Location_Encoded'] = le_location.fit_transform(df['Location'])
print(f'✅ Location encoded: {len(le_location.classes_)} unique locations')

# Save encoders for later use
import joblib
joblib.dump({'type': le_type, 'location': le_location}, 'label_encoders.pkl')
print('✅ Label encoders saved')""")

add_markdown_cell("""### 6.2 Create Additional Temporal Features""")

add_code_cell("""print_subsection('TEMPORAL FEATURE ENGINEERING')

# Weekend flag
df['IsWeekend'] = (df['DayOfWeek'] >= 5).astype(int)

# Time of day categories
df['TimeOfDay'] = pd.cut(df['Hour'], 
                          bins=[0, 6, 12, 18, 24],
                          labels=['Night', 'Morning', 'Afternoon', 'Evening'],
                          include_lowest=True)
df['TimeOfDay_Encoded'] = LabelEncoder().fit_transform(df['TimeOfDay'])

# Night time flag (high-risk hours)
df['IsNightTime'] = ((df['Hour'] >= 0) & (df['Hour'] < 6)).astype(int)

# Business hours flag
df['IsBusinessHours'] = ((df['Hour'] >= 9) & (df['Hour'] < 17)).astype(int)

print('✅ Temporal features created:')
print('   - IsWeekend')
print('   - TimeOfDay_Encoded')
print('   - IsNightTime')
print('   - IsBusinessHours')

# Display sample
df[['Hour', 'IsWeekend', 'TimeOfDay', 'IsNightTime', 'IsBusinessHours']].head(10)""")

add_markdown_cell("""### 6.3 Prepare Feature Matrix""")

add_code_cell("""print_subsection('FEATURE MATRIX PREPARATION')

# Define feature columns
feature_cols = [
    'Amount',
    'MerchantID',
    'TransactionType_Encoded',
    'Location_Encoded',
    'Hour',
    'DayOfWeek',
    'Day',
    'Month',
    'IsWeekend',
    'TimeOfDay_Encoded',
    'IsNightTime',
    'IsBusinessHours'
]

# Create feature matrix and target vector
X = df[feature_cols].copy()
y = df['IsFraud'].copy()

print(f'✅ Feature matrix created')
print(f'   Shape: {X.shape}')
print(f'   Features: {len(feature_cols)}')
print(f'\\nFeature list:')
for i, col in enumerate(feature_cols, 1):
    print(f'   {i}. {col}')

# Display first few rows
print('\\nFirst 5 rows of feature matrix:')
X.head()""")

add_markdown_cell("""### 6.4 Train-Test Split""")

add_code_cell("""print_subsection('TRAIN-TEST SPLIT')

# Split data (stratified to maintain class distribution)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2, 
    random_state=RANDOM_STATE,
    stratify=y
)

print(f'✅ Data split completed')
print(f'\\nTraining set:')
print(f'   Samples: {X_train.shape[0]:,}')
print(f'   Fraud cases: {y_train.sum():,} ({y_train.mean()*100:.2f}%)')
print(f'\\nTest set:')
print(f'   Samples: {X_test.shape[0]:,}')
print(f'   Fraud cases: {y_test.sum():,} ({y_test.mean()*100:.2f}%)')

# Verify stratification
print(f'\\n✅ Stratification verified:')
print(f'   Original fraud rate: {y.mean()*100:.2f}%')
print(f'   Train fraud rate: {y_train.mean()*100:.2f}%')
print(f'   Test fraud rate: {y_test.mean()*100:.2f}%')""")

add_markdown_cell("""### 6.5 Feature Scaling""")

add_code_cell("""print_subsection('FEATURE SCALING')

# Initialize scaler
scaler = StandardScaler()

# Fit on training data and transform both sets
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Convert back to DataFrame for easier handling
X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index)
X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns, index=X_test.index)

print('✅ Features scaled using StandardScaler')
print('\\nScaling statistics (mean, std):')
for col in X_train.columns[:5]:  # Show first 5
    print(f'   {col}: mean={scaler.mean_[X_train.columns.get_loc(col)]:.2f}, std={scaler.scale_[X_train.columns.get_loc(col)]:.2f}')

# Save scaler
joblib.dump(scaler, 'scaler.pkl')
print('\\n✅ Scaler saved for deployment')

# Display sample
print('\\nScaled features (first 5 rows):')
X_train_scaled.head()""")

# Section 7: Feature Engineering
add_markdown_cell("""<a id='7'></a>
## 7. 🎨 Advanced Feature Engineering

Let's create more sophisticated features to improve model performance.""")

add_markdown_cell("""### 7.1 Merchant Risk Features""")

add_code_cell("""print_section_header('ADVANCED FEATURE ENGINEERING')

# Calculate merchant statistics on training data only (to avoid data leakage)
merchant_fraud_rate = df.loc[X_train.index].groupby('MerchantID')['IsFraud'].mean()
merchant_trans_count = df.loc[X_train.index].groupby('MerchantID').size()
merchant_avg_amount = df.loc[X_train.index].groupby('MerchantID')['Amount'].mean()

# Map to both train and test
X_train_scaled['Merchant_FraudRate'] = df.loc[X_train.index, 'MerchantID'].map(merchant_fraud_rate).fillna(0)
X_test_scaled['Merchant_FraudRate'] = df.loc[X_test.index, 'MerchantID'].map(merchant_fraud_rate).fillna(0)

X_train_scaled['Merchant_TransCount'] = df.loc[X_train.index, 'MerchantID'].map(merchant_trans_count).fillna(0)
X_test_scaled['Merchant_TransCount'] = df.loc[X_test.index, 'MerchantID'].map(merchant_trans_count).fillna(0)

X_train_scaled['Merchant_AvgAmount'] = df.loc[X_train.index, 'MerchantID'].map(merchant_avg_amount).fillna(0)
X_test_scaled['Merchant_AvgAmount'] = df.loc[X_test.index, 'MerchantID'].map(merchant_avg_amount).fillna(0)

print('✅ Merchant risk features created:')
print('   - Merchant_FraudRate: Historical fraud rate')
print('   - Merchant_TransCount: Transaction volume')
print('   - Merchant_AvgAmount: Average transaction amount')""")

add_markdown_cell("""### 7.2 Location Risk Features""")

add_code_cell("""# Calculate location statistics on training data
location_fraud_rate = df.loc[X_train.index].groupby('Location')['IsFraud'].mean()
location_trans_count = df.loc[X_train.index].groupby('Location').size()

# Map to both sets
X_train_scaled['Location_FraudRate'] = df.loc[X_train.index, 'Location'].map(location_fraud_rate).fillna(0)
X_test_scaled['Location_FraudRate'] = df.loc[X_test.index, 'Location'].map(location_fraud_rate).fillna(0)

X_train_scaled['Location_TransCount'] = df.loc[X_train.index, 'Location'].map(location_trans_count).fillna(0)
X_test_scaled['Location_TransCount'] = df.loc[X_test.index, 'Location'].map(location_trans_count).fillna(0)

print('✅ Location risk features created:')
print('   - Location_FraudRate: Historical fraud rate by location')
print('   - Location_TransCount: Transaction volume by location')""")

add_markdown_cell("""### 7.3 Amount-Based Features""")

add_code_cell("""# Log transformation
X_train_scaled['Amount_Log'] = np.log1p(df.loc[X_train.index, 'Amount'])
X_test_scaled['Amount_Log'] = np.log1p(df.loc[X_test.index, 'Amount'])

# Z-score (already scaled, but let's create a separate feature)
X_train_scaled['Amount_Zscore'] = (df.loc[X_train.index, 'Amount'] - df.loc[X_train.index, 'Amount'].mean()) / df.loc[X_train.index, 'Amount'].std()
X_test_scaled['Amount_Zscore'] = (df.loc[X_test.index, 'Amount'] - df.loc[X_train.index, 'Amount'].mean()) / df.loc[X_train.index, 'Amount'].std()

print('✅ Amount-based features created:')
print('   - Amount_Log: Log-transformed amount')
print('   - Amount_Zscore: Standardized amount (outlier detection)')""")

add_markdown_cell("""### 7.4 Interaction Features""")

add_code_cell("""# Amount × Hour interaction
X_train_scaled['Amount_Hour_Interaction'] = X_train_scaled['Amount'] * X_train_scaled['Hour']
X_test_scaled['Amount_Hour_Interaction'] = X_test_scaled['Amount'] * X_test_scaled['Hour']

# Merchant risk × Amount
X_train_scaled['MerchantRisk_Amount'] = X_train_scaled['Merchant_FraudRate'] * X_train_scaled['Amount']
X_test_scaled['MerchantRisk_Amount'] = X_test_scaled['Merchant_FraudRate'] * X_test_scaled['Amount']

print('✅ Interaction features created:')
print('   - Amount_Hour_Interaction')
print('   - MerchantRisk_Amount')

print(f'\\n📊 Final feature count: {X_train_scaled.shape[1]}')
print('\\nAll features:')
for i, col in enumerate(X_train_scaled.columns, 1):
    print(f'   {i}. {col}')""")

print("Part 2 sections added successfully!")

# Section 8: Handling Class Imbalance
add_markdown_cell("""<a id='8'></a>
## 8. ⚖️ Handling Class Imbalance

This is the most critical step for fraud detection. Let's apply SMOTE to balance our classes.""")

add_code_cell("""print_section_header('HANDLING CLASS IMBALANCE WITH SMOTE')

print('Before SMOTE:')
print(f'   Legitimate: {(y_train == 0).sum():,} ({(y_train == 0).mean()*100:.2f}%)')
print(f'   Fraud: {(y_train == 1).sum():,} ({(y_train == 1).mean()*100:.2f}%)')
print(f'   Imbalance ratio: 1:{(y_train == 0).sum() / (y_train == 1).sum():.1f}')

# Apply SMOTE
smote = SMOTE(random_state=RANDOM_STATE)
X_train_balanced, y_train_balanced = smote.fit_resample(X_train_scaled, y_train)

print('\\nAfter SMOTE:')
print(f'   Legitimate: {(y_train_balanced == 0).sum():,} ({(y_train_balanced == 0).mean()*100:.2f}%)')
print(f'   Fraud: {(y_train_balanced == 1).sum():,} ({(y_train_balanced == 1).mean()*100:.2f}%)')
print(f'   Imbalance ratio: 1:{(y_train_balanced == 0).sum() / (y_train_balanced == 1).sum():.1f}')

# Visualize
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Before SMOTE
y_train.value_counts().plot(kind='bar', ax=axes[0], color=['green', 'red'], alpha=0.7)
axes[0].set_title('Class Distribution BEFORE SMOTE', fontweight='bold', fontsize=12)
axes[0].set_xlabel('Class')
axes[0].set_ylabel('Count')
axes[0].set_xticklabels(['Legitimate', 'Fraud'], rotation=0)
axes[0].grid(alpha=0.3)

# After SMOTE
pd.Series(y_train_balanced).value_counts().plot(kind='bar', ax=axes[1], color=['green', 'red'], alpha=0.7)
axes[1].set_title('Class Distribution AFTER SMOTE', fontweight='bold', fontsize=12)
axes[1].set_xlabel('Class')
axes[1].set_ylabel('Count')
axes[1].set_xticklabels(['Legitimate', 'Fraud'], rotation=0)
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.show()

print('\\n✅ SMOTE applied successfully!')
print('   Training set is now balanced for better model learning')""")

# Section 9: Model Development
add_markdown_cell("""<a id='9'></a>
## 9. 🤖 Model Development

Now let's train multiple models and compare their performance.""")

add_markdown_cell("""### 9.1 Model 1: Logistic Regression (Baseline)""")

add_code_cell("""print_section_header('MODEL 1: LOGISTIC REGRESSION')

# Train model
lr_model = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
lr_model.fit(X_train_balanced, y_train_balanced)

# Predictions
y_pred_lr = lr_model.predict(X_test_scaled)
y_pred_proba_lr = lr_model.predict_proba(X_test_scaled)[:, 1]

# Metrics
print('\\nPerformance Metrics:')
print(classification_report(y_test, y_pred_lr, target_names=['Legitimate', 'Fraud']))

# Confusion Matrix
cm_lr = confusion_matrix(y_test, y_pred_lr)
plot_confusion_matrix_custom(cm_lr, 'Logistic Regression - Confusion Matrix')

# ROC-AUC
roc_auc_lr = roc_auc_score(y_test, y_pred_proba_lr)
print(f'\\n🎯 ROC-AUC Score: {roc_auc_lr:.4f}')

# Store results
lr_results = calculate_metrics(y_test, y_pred_lr)
lr_results['ROC-AUC'] = roc_auc_lr
print('\\n✅ Logistic Regression trained!')""")

add_markdown_cell("""### 9.2 Model 2: Random Forest""")

add_code_cell("""print_section_header('MODEL 2: RANDOM FOREST')

# Train model
rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=15,
    min_samples_split=20,
    random_state=RANDOM_STATE,
    n_jobs=-1
)
rf_model.fit(X_train_balanced, y_train_balanced)

# Predictions
y_pred_rf = rf_model.predict(X_test_scaled)
y_pred_proba_rf = rf_model.predict_proba(X_test_scaled)[:, 1]

# Metrics
print('\\nPerformance Metrics:')
print(classification_report(y_test, y_pred_rf, target_names=['Legitimate', 'Fraud']))

# Confusion Matrix
cm_rf = confusion_matrix(y_test, y_pred_rf)
plot_confusion_matrix_custom(cm_rf, 'Random Forest - Confusion Matrix')

# ROC-AUC
roc_auc_rf = roc_auc_score(y_test, y_pred_proba_rf)
print(f'\\n🎯 ROC-AUC Score: {roc_auc_rf:.4f}')

# Store results
rf_results = calculate_metrics(y_test, y_pred_rf)
rf_results['ROC-AUC'] = roc_auc_rf
print('\\n✅ Random Forest trained!')""")

add_markdown_cell("""### 9.3 Model 3: XGBoost (Expected Best Performer)""")

add_code_cell("""print_section_header('MODEL 3: XGBOOST')

# Calculate scale_pos_weight for imbalanced data
scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

# Train model
xgb_model = XGBClassifier(
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1,
    scale_pos_weight=scale_pos_weight,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    eval_metric='logloss'
)
xgb_model.fit(X_train_scaled, y_train)  # Using original imbalanced data with scale_pos_weight

# Predictions
y_pred_xgb = xgb_model.predict(X_test_scaled)
y_pred_proba_xgb = xgb_model.predict_proba(X_test_scaled)[:, 1]

# Metrics
print('\\nPerformance Metrics:')
print(classification_report(y_test, y_pred_xgb, target_names=['Legitimate', 'Fraud']))

# Confusion Matrix
cm_xgb = confusion_matrix(y_test, y_pred_xgb)
plot_confusion_matrix_custom(cm_xgb, 'XGBoost - Confusion Matrix')

# ROC-AUC
roc_auc_xgb = roc_auc_score(y_test, y_pred_proba_xgb)
print(f'\\n🎯 ROC-AUC Score: {roc_auc_xgb:.4f}')

# Store results
xgb_results = calculate_metrics(y_test, y_pred_xgb)
xgb_results['ROC-AUC'] = roc_auc_xgb
print('\\n✅ XGBoost trained!')""")

add_markdown_cell("""### 9.4 Model 4: Isolation Forest (Anomaly Detection)""")

add_code_cell("""print_section_header('MODEL 4: ISOLATION FOREST')

# Train model (unsupervised)
contamination = y_train.mean()  # Expected fraud rate
iso_model = IsolationForest(
    contamination=contamination,
    random_state=RANDOM_STATE,
    n_jobs=-1
)
iso_model.fit(X_train_scaled)

# Predictions (convert -1 to 1 for fraud, 1 to 0 for legitimate)
y_pred_iso = iso_model.predict(X_test_scaled)
y_pred_iso = np.where(y_pred_iso == -1, 1, 0)

# Metrics
print('\\nPerformance Metrics:')
print(classification_report(y_test, y_pred_iso, target_names=['Legitimate', 'Fraud']))

# Confusion Matrix
cm_iso = confusion_matrix(y_test, y_pred_iso)
plot_confusion_matrix_custom(cm_iso, 'Isolation Forest - Confusion Matrix')

# Store results
iso_results = calculate_metrics(y_test, y_pred_iso)
print('\\n✅ Isolation Forest trained!')""")

# Section 10: Model Evaluation
add_markdown_cell("""<a id='10'></a>
## 10. 📊 Model Evaluation & Comparison

Let's compare all models and select the best performer.""")

add_markdown_cell("""### 10.1 Performance Comparison Table""")

add_code_cell("""print_section_header('MODEL COMPARISON')

# Create comparison DataFrame
comparison_df = pd.DataFrame({
    'Logistic Regression': lr_results,
    'Random Forest': rf_results,
    'XGBoost': xgb_results,
    'Isolation Forest': iso_results
}).T

print('\\n📊 Model Performance Comparison:')
print(comparison_df.round(4))

# Visualize comparison
fig, axes = plt.subplots(2, 2, figsize=(15, 10))

metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
for idx, metric in enumerate(metrics):
    ax = axes[idx // 2, idx % 2]
    comparison_df[metric].plot(kind='bar', ax=ax, color='skyblue', alpha=0.7)
    ax.set_title(f'{metric} Comparison', fontweight='bold')
    ax.set_ylabel(metric)
    ax.set_xlabel('Model')
    ax.grid(alpha=0.3)
    ax.set_xticklabels(comparison_df.index, rotation=45, ha='right')
    
    # Add value labels on bars
    for i, v in enumerate(comparison_df[metric]):
        ax.text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom')

plt.tight_layout()
plt.show()

# Find best model
best_model_name = comparison_df['F1-Score'].idxmax()
print(f'\\n🏆 BEST MODEL: {best_model_name}')
print(f'   F1-Score: {comparison_df.loc[best_model_name, "F1-Score"]:.4f}')
print(f'   Recall: {comparison_df.loc[best_model_name, "Recall"]:.4f}')
print(f'   Precision: {comparison_df.loc[best_model_name, "Precision"]:.4f}')""")

add_markdown_cell("""### 10.2 ROC Curves Comparison""")

add_code_cell("""print_subsection('ROC CURVES COMPARISON')

plt.figure(figsize=(10, 8))

# Logistic Regression
fpr_lr, tpr_lr, _ = roc_curve(y_test, y_pred_proba_lr)
plt.plot(fpr_lr, tpr_lr, label=f'Logistic Regression (AUC = {roc_auc_lr:.3f})', linewidth=2)

# Random Forest
fpr_rf, tpr_rf, _ = roc_curve(y_test, y_pred_proba_rf)
plt.plot(fpr_rf, tpr_rf, label=f'Random Forest (AUC = {roc_auc_rf:.3f})', linewidth=2)

# XGBoost
fpr_xgb, tpr_xgb, _ = roc_curve(y_test, y_pred_proba_xgb)
plt.plot(fpr_xgb, tpr_xgb, label=f'XGBoost (AUC = {roc_auc_xgb:.3f})', linewidth=2)

# Random classifier
plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier', linewidth=2)

plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('ROC Curves - Model Comparison', fontsize=14, fontweight='bold')
plt.legend(loc='lower right', fontsize=10)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

print('\\n💡 INTERPRETATION:')
print('   - Closer to top-left corner = Better performance')
print('   - AUC closer to 1.0 = Better discrimination')
print(f'   - Best AUC: {max(roc_auc_lr, roc_auc_rf, roc_auc_xgb):.4f}')""")

add_markdown_cell("""### 10.3 Precision-Recall Curves""")

add_code_cell("""print_subsection('PRECISION-RECALL CURVES')

plt.figure(figsize=(10, 8))

# Logistic Regression
precision_lr, recall_lr, _ = precision_recall_curve(y_test, y_pred_proba_lr)
plt.plot(recall_lr, precision_lr, label='Logistic Regression', linewidth=2)

# Random Forest
precision_rf, recall_rf, _ = precision_recall_curve(y_test, y_pred_proba_rf)
plt.plot(recall_rf, precision_rf, label='Random Forest', linewidth=2)

# XGBoost
precision_xgb, recall_xgb, _ = precision_recall_curve(y_test, y_pred_proba_xgb)
plt.plot(recall_xgb, precision_xgb, label='XGBoost', linewidth=2)

plt.xlabel('Recall', fontsize=12)
plt.ylabel('Precision', fontsize=12)
plt.title('Precision-Recall Curves - Model Comparison', fontsize=14, fontweight='bold')
plt.legend(loc='best', fontsize=10)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

print('\\n💡 INTERPRETATION:')
print('   - For imbalanced data, PR curves are more informative than ROC')
print('   - Higher curve = Better performance')
print('   - Trade-off between precision and recall is visible')""")

# Save and finish
with open('notebooks/01_comprehensive_fraud_detection.ipynb', 'w') as f:
    json.dump(notebook, f, indent=2)

print("\\n✅ Part 2 added successfully!")
print(f"📊 Total cells now: {len(notebook['cells'])}")
