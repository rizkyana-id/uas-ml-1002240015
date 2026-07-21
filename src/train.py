import pandas as pd
import numpy as np
import os
import json
import joblib
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, MinMaxScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

# ANSI Colors
CYAN = '\033[96m'
GREEN = '\033[92m'
YELLOW = '\033[93m'
BOLD = '\033[1m'
RESET = '\033[0m'

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(script_dir)
    data_path = os.path.join(project_dir, 'data', 'shipping.csv')
    models_dir = os.path.join(project_dir, 'models')
    os.makedirs(models_dir, exist_ok=True)
    
    print(f"\n{CYAN}{BOLD}=================================================={RESET}")
    print(f"{CYAN}{BOLD}          ⚙️  PROSES PELATIHAN MODEL (TRAINING){RESET}")
    print(f"{CYAN}{BOLD}=================================================={RESET}")
    
    df = pd.read_csv(data_path)
    if 'ID' in df.columns:
        df = df.drop(columns=['ID'])
        
    X = df.drop(columns=['Reached.on.Time_Y.N'])
    y = df['Reached.on.Time_Y.N']
    
    print(f"\n{YELLOW}[1/4] Melakukan Stratified Train-Test Split (80/20)...{RESET}")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    test_data = X_test.copy()
    test_data['Reached.on.Time_Y.N'] = y_test
    test_data.to_csv(os.path.join(project_dir, 'data', 'test_data.csv'), index=False)
    
    numeric_features = ['Customer_care_calls', 'Customer_rating', 'Cost_of_the_Product', 
                       'Prior_purchases', 'Discount_offered', 'Weight_in_gms']
    categorical_features = ['Warehouse_block', 'Mode_of_Shipment', 'Product_importance', 'Gender']
    
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])
    
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced'),
        'Random Forest': RandomForestClassifier(random_state=42, class_weight='balanced'),
        'Gradient Boosting': GradientBoostingClassifier(random_state=42)
    }
    
    print(f"\n{YELLOW}[2/4] Membandingkan 3 Algoritma (5-Fold CV - Metrik: ROC AUC)...{RESET}")
    for name, model in models.items():
        clf = Pipeline(steps=[('preprocessor', preprocessor), ('classifier', model)])
        cv_scores = cross_val_score(clf, X_train, y_train, cv=5, scoring='roc_auc')
        print(f"      🔹 {name:<20}: {BOLD}{cv_scores.mean():.4f}{RESET} (+/- {cv_scores.std():.4f})")
    
    print(f"\n{YELLOW}[3/4] Melakukan Hyperparameter Tuning untuk Random Forest...{RESET}")
    rf_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor), 
        ('classifier', RandomForestClassifier(random_state=42, class_weight='balanced'))
    ])
    
    param_grid = {
        'classifier__n_estimators': [100, 200],
        'classifier__max_depth': [5, 10, None],
        'classifier__min_samples_split': [2, 5]
    }
    
    grid_search = GridSearchCV(rf_pipeline, param_grid, cv=5, scoring='roc_auc', n_jobs=-1)
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    print(f"      🔸 {BOLD}Parameter Terbaik{RESET} : {grid_search.best_params_}")
    print(f"      🔸 {BOLD}ROC AUC Tertinggi{RESET} : {GREEN}{grid_search.best_score_:.4f}{RESET}")
    
    print(f"\n{YELLOW}[4/4] Menyimpan Model dan Metadata...{RESET}")
    model_path = os.path.join(models_dir, 'model.joblib')
    joblib.dump(best_pipeline, model_path)
    
    metadata = {
        "target": "Reached.on.Time_Y.N",
        "features": numeric_features + categorical_features,
        "best_model": "Random Forest",
        "best_cv_roc_auc": grid_search.best_score_,
        "best_params": grid_search.best_params_
    }
    
    with open(os.path.join(models_dir, 'metadata.json'), 'w') as f:
        json.dump(metadata, f, indent=4)
        
    print(f"{GREEN}✅ [SUKSES] Model 'model.joblib' dan 'metadata.json' tersimpan di folder 'models/'.{RESET}\n")
    
if __name__ == "__main__":
    main()
