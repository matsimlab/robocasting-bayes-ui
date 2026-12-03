import numpy as np
import streamlit as st
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
from sklearn.model_selection import cross_val_score, cross_val_predict, KFold, LeaveOneOut
from sklearn.metrics import r2_score

# Only use 3 features to match robocasting analysis
FEATURES = ['slicer_nozzle_speed', 'slicer_extrusion_multiplier', 'layer_count']

# Columns used for tracking, not as features
METADATA_COLUMNS = ['id', 'suggestion_id', 'archived', 'batch_id']


def make_gpr(n_restarts_optimizer=5):
    """Create a GPR with the fixed GPR_RBF+White configuration from robocasting"""
    # GPR_RBF+White: ConstantKernel * RBF + WhiteKernel
    kernel = ConstantKernel(1.0) * RBF(length_scale=1.0) + WhiteKernel(noise_level=0.1)
    # alpha=1e-10 for numerical stability with WhiteKernel
    return GaussianProcessRegressor(
        kernel=kernel,
        alpha=1e-10,
        n_restarts_optimizer=n_restarts_optimizer,
        normalize_y=True,
        random_state=42
    )


def prepare_training_data(data):
    """Clean experiment data for training and add avg_width/avg_height targets.

    Drops metadata columns, fills missing layer_count with 1 and drops rows with
    remaining NaN values. Returns a new DataFrame (possibly empty).
    """
    data = data.drop(columns=[col for col in METADATA_COLUMNS if col in data.columns])
    if 'layer_count' in data.columns:
        data['layer_count'] = data['layer_count'].fillna(1)
    else:
        data['layer_count'] = 1
    data = data.dropna().copy()
    data['avg_height'] = (data['height_1'] + data['height_2'] + data['height_3']) / 3
    data['avg_width'] = (data['width_1'] + data['width_2'] + data['width_3']) / 3
    return data


def _loo_cv_metrics(model, X, y):
    """Leave-one-out metrics for small datasets where k-fold is not meaningful.

    R² is computed over the pooled held-out predictions, so it has no spread.
    """
    y_pred = cross_val_predict(model, X, y, cv=LeaveOneOut())
    abs_errors = np.abs(y - y_pred)
    return {
        'mae_mean': abs_errors.mean(),
        'mae_std': abs_errors.std(),
        'r2_mean': r2_score(y, y_pred),
        'r2_std': 0.0
    }


@st.cache_resource
def train_gpr_models(data):
    """
    Train fixed GPR models for width and height prediction with nested CV evaluation.
    Uses GPR_RBF+White configuration from robocasting (fixed hyperparameters, no tuning).
    Expects the data of a single batch.
    Returns: (width_model, height_model, cv_metrics)
    """
    if data.empty:
        st.error("No data available for training")
        return None, None, None

    st.info(f"Starting training with {len(data)} rows")

    # Check for NaN values in each column before dropping (excluding metadata columns)
    nan_summary = data.drop(columns=[col for col in METADATA_COLUMNS if col in data.columns]).isnull().sum()
    if 'layer_count' in nan_summary:
        null_layer_count = nan_summary.pop('layer_count')
        if null_layer_count > 0:
            st.info(f"Found {null_layer_count} NULL layer_count values, setting to 1")
    if nan_summary.sum() > 0:
        st.warning(f"Found NaN values in training data:\n{nan_summary[nan_summary > 0]}")

    data_before_drop = len(data)
    data = prepare_training_data(data)

    if len(data) < data_before_drop:
        st.info(f"Dropped {data_before_drop - len(data)} rows with NaN values in training features")

    if len(data) < 3:
        st.error(f"At least 3 valid experiments are needed to train a model, found {len(data)}.")
        return None, None, None

    # Features (input parameters) - MATCH ROBOCASTING EXACTLY
    from sklearn.preprocessing import StandardScaler

    features = FEATURES
    X_raw = data[features].values

    # Scale features like robocasting does
    scaler = StandardScaler()
    X = scaler.fit_transform(X_raw)

    # Targets (average width and height)
    y_width = data['avg_width'].values
    y_height = data['avg_height'].values

    st.info(f"Using {len(features)} features (matching robocasting): {features}")

    # Display training message
    st.info("Training GPR models with fixed hyperparameters (GPR_RBF+White configuration)...")

    # Create GPR models with fixed hyperparameters (no tuning)
    width_model = make_gpr()
    height_model = make_gpr()

    if len(X) >= 10:
        # Perform nested cross-validation for evaluation
        st.info("Evaluating models using 5-fold cross-validation...")
        cv = KFold(n_splits=5, shuffle=True, random_state=42)

        # Evaluate width model
        width_mae_scores = -cross_val_score(
            width_model, X, y_width,
            cv=cv,
            scoring='neg_mean_absolute_error',
            n_jobs=-1
        )

        width_r2_scores = cross_val_score(
            width_model, X, y_width,
            cv=cv,
            scoring='r2',
            n_jobs=-1
        )

        # Evaluate height model
        height_mae_scores = -cross_val_score(
            height_model, X, y_height,
            cv=cv,
            scoring='neg_mean_absolute_error',
            n_jobs=-1
        )

        height_r2_scores = cross_val_score(
            height_model, X, y_height,
            cv=cv,
            scoring='r2',
            n_jobs=-1
        )

        # Store CV metrics
        cv_metrics = {
            'width': {
                'mae_mean': width_mae_scores.mean(),
                'mae_std': width_mae_scores.std(),
                'r2_mean': width_r2_scores.mean(),
                'r2_std': width_r2_scores.std()
            },
            'height': {
                'mae_mean': height_mae_scores.mean(),
                'mae_std': height_mae_scores.std(),
                'r2_mean': height_r2_scores.mean(),
                'r2_std': height_r2_scores.std()
            },
            'n_samples': len(X),
            'n_folds': 5
        }
    else:
        # Too few experiments for 5 folds (typical for a new batch) - use leave-one-out
        st.info("Evaluating models using leave-one-out cross-validation (fewer than 10 experiments)...")
        cv_metrics = {
            'width': _loo_cv_metrics(width_model, X, y_width),
            'height': _loo_cv_metrics(height_model, X, y_height),
            'n_samples': len(X),
            'n_folds': len(X)
        }

    # Train final models on all data
    st.info("Training final models on full dataset...")
    width_model.fit(X, y_width)
    height_model.fit(X, y_height)

    st.success("✅ Model training and evaluation complete!")

    # Store scaler and feature list in the models for prediction
    width_model._scaler = scaler
    width_model._features = features
    height_model._scaler = scaler
    height_model._features = features

    return width_model, height_model, cv_metrics

def make_prediction(params, models):
    """Make width and height predictions with uncertainty"""
    width_model, height_model, cv_metrics = models

    # Ensure layer_count is present in params
    if 'layer_count' not in params:
        params['layer_count'] = 1  # Default value

    # Extract only the features that were used in training (3 features)
    features = width_model._features  # ['slicer_nozzle_speed', 'slicer_extrusion_multiplier', 'layer_count']
    scaler = width_model._scaler
    
    # Build feature vector in correct order
    X_raw = np.array([[
        params['slicer_nozzle_speed'],
        params['slicer_extrusion_multiplier'],
        params['layer_count']
    ]])
    
    # Scale features using the same scaler from training
    X = scaler.transform(X_raw)

    # Get predictions
    width_pred, width_std = width_model.predict(X, return_std=True)
    height_pred, height_std = height_model.predict(X, return_std=True)

    return {
        'width': float(width_pred[0]),
        'width_uncertainty': float(width_std[0] * 1.96),  # 95% confidence interval
        'height': float(height_pred[0]),
        'height_uncertainty': float(height_std[0] * 1.96),  # 95% confidence interval
        'width_model_kernel': str(width_model.kernel_),
        'height_model_kernel': str(height_model.kernel_),
        'width_model_alpha': float(width_model.alpha),
        'height_model_alpha': float(height_model.alpha),
        'width_model_normalize_y': bool(width_model.normalize_y),
        'height_model_normalize_y': bool(height_model.normalize_y),
        # Include CV metrics in prediction results
        'cv_metrics': cv_metrics,
        # Multi-fidelity models expose the learned scale factor between batches
        'width_rho': getattr(width_model, 'rho_', None),
        'height_rho': getattr(height_model, 'rho_', None)
    }
