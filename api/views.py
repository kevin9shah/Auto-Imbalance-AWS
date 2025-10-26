import pandas as pd
import numpy as np
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework.parsers import MultiPartParser, FormParser
from rest_framework.permissions import AllowAny
from rest_framework.exceptions import ValidationError
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from imblearn.over_sampling import SMOTE, ADASYN
from imblearn.under_sampling import RandomUnderSampler
import json
from .visualizations import VisualizationGenerator

class BalanceView(APIView):
    authentication_classes = []
    permission_classes = [AllowAny]
    parser_classes = (MultiPartParser, FormParser)
    
    MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB

    def validate_file(self, file):
        if file.size > self.MAX_FILE_SIZE:
            raise ValidationError(f"File size cannot exceed {self.MAX_FILE_SIZE / 1024 / 1024}MB")
        
        if not file.name.endswith('.csv'):
            raise ValidationError("Only CSV files are supported")

    def get_dataset_stats(self, df):
        stats = {
            'total_rows': len(df),
            'total_columns': len(df.columns),
            'missing_values': df.isnull().sum().to_dict(),
            'column_types': df.dtypes.astype(str).to_dict(),
        }
        return stats

    def preprocess_data(self, X_train, X_test):
        """Preprocess the data by scaling numeric features."""
        # Convert to numpy arrays if needed
        if isinstance(X_train, pd.DataFrame):
            X_train = X_train.values
        if isinstance(X_test, pd.DataFrame):
            X_test = X_test.values
            
        # Scale the features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        return X_train_scaled, X_test_scaled

    def get_model_metrics(self, model, X_train, X_test, y_train, y_test, model_name):
        """Calculate metrics for a model and return prediction probabilities for visualizations."""
        try:
            # Fit model and make predictions
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            
            # Calculate basic metrics
            metrics = {
                f"{model_name}_accuracy": float(accuracy_score(y_test, y_pred)),
                f"{model_name}_precision": float(precision_score(y_test, y_pred, average='weighted')),
                f"{model_name}_recall": float(recall_score(y_test, y_pred, average='weighted')),
                f"{model_name}_f1": float(f1_score(y_test, y_pred, average='weighted'))
            }
            
            # Calculate ROC AUC and get prediction probabilities
            y_pred_proba = None
            try:
                if hasattr(model, 'predict_proba'):
                    y_pred_proba = model.predict_proba(X_test)
                    if y_pred_proba.shape[1] == 2:  # Binary classification
                        metrics[f"{model_name}_roc_auc"] = float(roc_auc_score(y_test, y_pred_proba[:, 1]))
                    else:  # Multi-class
                        metrics[f"{model_name}_roc_auc"] = float(roc_auc_score(y_test, y_pred_proba, multi_class='ovr'))
                else:
                    metrics[f"{model_name}_roc_auc"] = 0.0
            except (AttributeError, ValueError) as e:
                print(f"ROC AUC calculation failed for {model_name}: {str(e)}")
                metrics[f"{model_name}_roc_auc"] = 0.0
                
            return metrics, y_pred_proba
                
        except Exception as e:
            print(f"Error in get_model_metrics for {model_name}: {str(e)}")
            return {
                f"{model_name}_accuracy": 0.0,
                f"{model_name}_precision": 0.0,
                f"{model_name}_recall": 0.0,
                f"{model_name}_f1": 0.0,
                f"{model_name}_roc_auc": 0.0
            }, None

    def get_feature_importance(self, X, y, feature_names):
        """Get feature importance using a RandomForestClassifier."""
        try:
            # Ensure we have enough samples
            if len(y) < 5 or len(np.unique(y)) < 2:
                return {}

            # Train a RandomForestClassifier to get feature importances
            model = RandomForestClassifier(n_estimators=100, random_state=42)
            model.fit(X, y)

            # Get feature importances
            importances = model.feature_importances_
            feature_importance = {name: imp for name, imp in zip(feature_names, importances)}

            # Sort by importance
            sorted_importance = sorted(feature_importance.items(), key=lambda item: item[1], reverse=True)
            
            return dict(sorted_importance)

        except Exception as e:
            print(f"Error calculating feature importance: {str(e)}")
            return {}

    def get_metrics(self, X, y):
        try:
            # Convert to numpy arrays for consistent handling
            if isinstance(X, pd.DataFrame):
                X = X.values
            elif isinstance(X, list):
                X = np.array(X)
            
            if isinstance(y, pd.Series):
                y = y.values
            elif isinstance(y, list):
                y = np.array(y)
            
            # Ensure we have enough samples for splitting
            if len(y) < 5:
                raise ValueError("Not enough samples to calculate metrics")
                
            # Ensure we have at least two classes
            if len(np.unique(y)) < 2:
                raise ValueError("Need at least two classes to calculate metrics")
                
            # Split the data
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            
            # Preprocess the data
            X_train_scaled, X_test_scaled = self.preprocess_data(X_train, X_test)
            
            # Initialize models with adjusted parameters
            models = {
                'logistic': LogisticRegression(max_iter=5000, solver='lbfgs', multi_class='ovr'),
                'rf': RandomForestClassifier(n_estimators=100, random_state=42),
                'svm': SVC(kernel='rbf', probability=True, random_state=42)
            }

            # Get metrics for each model and collect prediction probabilities
            metrics = {}
            y_pred_probas = []
            model_names = []
            
            for model_name, model in models.items():
                print(f"Training {model_name}...")
                try:
                    model_metrics, y_pred_proba = self.get_model_metrics(
                        model, X_train_scaled, X_test_scaled, y_train, y_test, model_name
                    )
                    metrics.update(model_metrics)
                    
                    # Ensure y_pred_proba is the right shape for binary classification
                    if y_pred_proba is not None and y_pred_proba.shape[1] == 2:
                        y_pred_proba = y_pred_proba[:, 1]  # Get probability of positive class
                    
                    y_pred_probas.append(y_pred_proba)
                    model_names.append(model_name)
                except Exception as e:
                    print(f"Error with {model_name}: {str(e)}")
                    metrics.update({
                        f"{model_name}_accuracy": 0.0,
                        f"{model_name}_precision": 0.0,
                        f"{model_name}_recall": 0.0,
                        f"{model_name}_f1": 0.0,
                        f"{model_name}_roc_auc": 0.0
                    })
                    y_pred_probas.append(None)
                    model_names.append(model_name)
            
            # Add debugging information
            print(f"Data shapes - X_train: {X_train_scaled.shape}, X_test: {X_test_scaled.shape}")
            print(f"Class distribution - train: {Counter(y_train)}, test: {Counter(y_test)}")
            print(f"Calculated metrics: {metrics}")
            
            return metrics, y_test, y_pred_probas, model_names
            
        except Exception as e:
            print(f"Error calculating metrics: {str(e)}")
            print(f"Data types - X: {type(X)}, y: {type(y)}")
            if isinstance(X, (np.ndarray, pd.DataFrame)):
                print(f"X shape: {X.shape}")
            if isinstance(y, (np.ndarray, pd.Series)):
                print(f"y shape: {len(y)}")
            
            metrics = {}
            for model_name in ['logistic', 'rf', 'svm']:
                metrics.update({
                    f"{model_name}_accuracy": 0.0,
                    f"{model_name}_precision": 0.0,
                    f"{model_name}_recall": 0.0,
                    f"{model_name}_f1": 0.0,
                    f"{model_name}_roc_auc": 0.0
                })
            return metrics, None, [], []

    def preprocess_features(self, df):
        """Preprocess features by handling missing values and categorical data."""
        try:
            print("Starting feature preprocessing...")
            
            # Check for non-numeric data
            numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns
            categorical_cols = df.select_dtypes(include=['object', 'category']).columns
            
            print(f"Found {len(numeric_cols)} numeric columns and {len(categorical_cols)} categorical columns")
            
            # Handle missing values
            total_missing = df.isnull().sum().sum()
            print(f"Total missing values: {total_missing}")
            
            # For numeric columns, fill missing values with median
            for col in numeric_cols:
                missing = df[col].isnull().sum()
                if missing > 0:
                    print(f"Filling {missing} missing values in numeric column {col}")
                    df[col] = df[col].fillna(df[col].median())
            
            # For categorical columns, fill missing values with mode
            for col in categorical_cols:
                missing = df[col].isnull().sum()
                if missing > 0:
                    print(f"Filling {missing} missing values in categorical column {col}")
                    df[col] = df[col].fillna(df[col].mode()[0])
            
            # Convert categorical columns to numeric using label encoding
            for col in categorical_cols:
                print(f"Encoding categorical column: {col}")
                print(f"Unique values before encoding: {df[col].unique()}")
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col])
                print(f"Unique values after encoding: {df[col].unique()}")
            
            # Verify all columns are numeric
            non_numeric = df.select_dtypes(exclude=['int64', 'float64']).columns
            if len(non_numeric) > 0:
                return None, f"Columns still non-numeric after preprocessing: {list(non_numeric)}"
            
            print("Preprocessing completed successfully")
            return df, None
            
        except Exception as e:
            print(f"Error in preprocessing: {str(e)}")
            import traceback
            print(f"Traceback: {traceback.format_exc()}")
            return None, str(e)

    def apply_balancing(self, X, y, method):
        """Apply the specified balancing method to the dataset."""
        try:
            print(f"Applying {method} balancing...")
            
            if method == 'smote':
                sampler = SMOTE(random_state=42)
            elif method == 'adasyn':
                sampler = ADASYN(random_state=42)
            elif method == 'random_under':
                sampler = RandomUnderSampler(random_state=42)
            else:
                raise ValueError(f"Unknown balancing method: {method}")
            
            X_balanced, y_balanced = sampler.fit_resample(X, y)
            print(f"Balanced dataset shape: X={X_balanced.shape}, y={y_balanced.shape}")
            
            return X_balanced, y_balanced
            
        except Exception as e:
            print(f"Error applying balancing: {str(e)}")
            raise e

    def post(self, request, *args, **kwargs):
        try:
            # Check if request has FILES
            if not request.FILES:
                print("No files in request")
                return Response({
                    'success': False,
                    'error': 'No file uploaded',
                    'detail': 'Request does not contain any files'
                }, status=400)

            # Get the file from request
            file = request.FILES.get('file')
            if not file:
                print("File field not found in request")
                return Response({
                    'success': False,
                    'error': 'No file uploaded',
                    'detail': 'File field not found in request'
                }, status=400)
            
            # Validate file size and type
            try:
                self.validate_file(file)
            except ValidationError as e:
                print(f"File validation error: {str(e)}")
                return Response({
                    'success': False,
                    'error': str(e),
                    'detail': 'File validation failed'
                }, status=400)
            
            try:
                # Print file details for debugging
                print(f"File name: {file.name}")
                print(f"File size: {file.size}")
                
                # Read the CSV file with error handling
                df = pd.read_csv(file)
                print(f"DataFrame shape: {df.shape}")
                print(f"DataFrame columns: {df.columns.tolist()}")
            except pd.errors.EmptyDataError:
                print("Empty CSV file")
                return Response({
                    'success': False,
                    'error': 'The uploaded file is empty',
                    'detail': 'CSV file contains no data'
                }, status=400)
            except pd.errors.ParserError as e:
                print(f"CSV parsing error: {str(e)}")
                return Response({
                    'success': False,
                    'error': 'Unable to parse CSV file',
                    'detail': str(e)
                }, status=400)
            except Exception as e:
                print(f"Unexpected error reading file: {str(e)}")
                return Response({
                    'success': False,
                    'error': 'Error reading CSV file',
                    'detail': str(e)
                }, status=400)
            
            # Basic validation
            if df.empty:
                print("Empty DataFrame after reading")
                return Response({
                    'success': False,
                    'error': 'The uploaded file is empty',
                    'detail': 'DataFrame is empty after reading'
                }, status=400)
            
            if len(df.columns) < 2:
                raise ValidationError("Dataset must have at least two columns (features and target)")
            
            # Get dataset statistics before processing
            stats = self.get_dataset_stats(df)
            
            # Preprocess features
            processed_df, error = self.preprocess_features(df)
            if error:
                raise ValidationError(f"Error preprocessing features: {error}")
            
            # Assuming last column is target variable
            X = processed_df.iloc[:, :-1]
            y = processed_df.iloc[:, -1]
            
            # Validate data types - check if all are numeric
            if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in X.dtypes):
                print(f"Feature dtypes: {X.dtypes}")
                raise ValidationError("All features must be numeric after preprocessing")
            
            # Get the balancing method from request
            method = request.data.get('method', 'smote')
            
            try:
                # Get metrics for imbalanced dataset
                print("\nCalculating metrics for imbalanced dataset...")
                imbalanced_metrics, y_test_imbalanced, y_pred_probas_imbalanced, model_names = self.get_metrics(X, y)
                
                # Get feature importance
                print("\nCalculating feature importance...")
                feature_importance = self.get_feature_importance(X, y, X.columns)
                
                # Calculate class distribution for imbalanced dataset
                imbalanced_dist = y.value_counts().to_dict()
                
                # Apply balancing
                print(f"\nApplying {method} balancing...")
                X_balanced, y_balanced = self.apply_balancing(X, y, method)
                
                # Get metrics for balanced dataset
                print("\nCalculating metrics for balanced dataset...")
                balanced_metrics, y_test_balanced, y_pred_probas_balanced, _ = self.get_metrics(X_balanced, y_balanced)
                
                # Calculate class distribution for balanced dataset
                balanced_dist = pd.Series(y_balanced).value_counts().to_dict()
                
                # Create balanced dataset DataFrame
                balanced_df = pd.DataFrame(X_balanced, columns=processed_df.columns[:-1])
                balanced_df[processed_df.columns[-1]] = y_balanced
                
                # Convert the balanced DataFrame to a format suitable for JSON
                balanced_data = {
                    'columns': balanced_df.columns.tolist(),
                    'data': balanced_df.values.tolist()
                }
                
                # Generate visualizations
                print("\nGenerating visualizations...")
                visualizations = {}
                
                try:
                    # Generate visualizations for balanced dataset (better for ROC/PR curves)
                    if y_test_balanced is not None and len(y_pred_probas_balanced) > 0:
                        visualizations = VisualizationGenerator.generate_all_visualizations(
                            imbalanced_dist=imbalanced_dist,
                            balanced_dist=balanced_dist,
                            method=method,
                            feature_importance=feature_importance,
                            models_metrics=balanced_metrics,
                            y_test=y_test_balanced,
                            y_pred_probas=y_pred_probas_balanced,
                            model_names=model_names
                        )
                    else:
                        print("Warning: Could not generate ROC/PR curves due to missing test data")
                        # Still generate class distribution and feature importance plots
                        if imbalanced_dist and balanced_dist:
                            class_dist_plot = VisualizationGenerator.create_class_distribution_plot(
                                imbalanced_dist, balanced_dist, method
                            )
                            if class_dist_plot:
                                visualizations['class_distribution'] = class_dist_plot
                        
                        if feature_importance:
                            feature_imp_plot = VisualizationGenerator.create_feature_importance_plot(feature_importance)
                            if feature_imp_plot:
                                visualizations['feature_importance'] = feature_imp_plot
                                
                except Exception as e:
                    print(f"Error generating visualizations: {str(e)}")
                    visualizations = {}
                
                response_data = {
                    'success': True,
                    'message': 'File processed successfully',
                    'dataset_stats': stats,
                    'imbalanced_metrics': imbalanced_metrics,
                    'balanced_metrics': balanced_metrics,
                    'imbalanced_dist': imbalanced_dist,
                    'balanced_dist': balanced_dist,
                    'balanced_data': json.dumps(balanced_data),
                    'feature_importance': feature_importance,
                    'visualizations': visualizations,
                }
                
                return Response(response_data)
                
            except Exception as e:
                print(f"Error in metrics calculation: {str(e)}")
                print(f"Data shapes - X: {X.shape}, y: {y.shape}")
                print(f"Data types - X: {X.dtypes}")
                print(f"Unique values in y: {np.unique(y, return_counts=True)}")
                raise ValidationError(f"Error calculating metrics: {str(e)}")
            
        except ValidationError as e:
            error_response = {
                'success': False,
                'error': str(e),
                'detail': 'Validation error occurred during processing'
            }
            print(f"Validation error response: {error_response}")
            return Response(error_response, status=400)
        except Exception as e:
            print(f"Unexpected error: {str(e)}")
            error_response = {
                'success': False,
                'error': str(e),
                'detail': 'An unexpected error occurred while processing the dataset'
            }
            print(f"Error response: {error_response}")
            return Response(error_response, status=400)