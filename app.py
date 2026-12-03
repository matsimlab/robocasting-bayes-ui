"""Robocasting Bayesian Optimization Web Application

Interactive Streamlit interface for GPR-based parameter optimization in robocasting/direct ink writing.
Provides experiment management, prediction, and Bayesian optimization for dimensional accuracy
in additive manufacturing of ceramic structures.

Main Components:
    - Data Explorer: View/archive experimental records, manage batches, visualization
    - Predictions: GPR predictions with 95% confidence intervals and CV metrics
    - Next Experiment: Bayesian optimization for parameter selection (single point or design space)
    - Model Comparison: Leave-one-out comparison of single-batch vs multi-fidelity models
    - Add New Data: Manual data entry with validation and suggestion linking
    - Optimization History: Track all suggestions and export history

Methodology:
    Uses fixed GPR models (RBF + WhiteKernel) to predict dimensional outcomes, then applies
    Bayesian optimization to minimize mismatch between target and predicted dimensions.
    Optimizes only 3 parameters (nozzle speed, extrusion multiplier, layer count) based on
    feature importance analysis from companion ML study.

    Experiments are grouped in batches (ink material / powder). Models are trained either
    within the target batch (single batch) or across two batches with a two-level AR1
    multi-fidelity model: many cheap low-fidelity experiments (e.g. SiO2) inform a few
    expensive high-fidelity ones (e.g. MoSi2). The model is chosen in the sidebar.

Author: Nazarii Mediukh
Institution: Institute for Problems of Materials Science, NASU
License: MIT
Related: https://doi.org/10.5281/zenodo.17782507
"""

import streamlit as st
import pandas as pd
import numpy as np

# Set page config - must be the first Streamlit command
st.set_page_config(
    page_title="Robocasting Experiments",
    page_icon="🤖",
    layout="wide"
)

# Import modules
from database import init_db, get_data, get_data_for_display, add_data_point, delete_data_point, \
    delete_multiple_data_points, get_suggested_experiments, get_suggested_experiments_for_dropdown, get_suggestion_by_id, \
    archive_data_point, unarchive_data_point, archive_multiple_data_points, get_batches, add_batch, update_batch, \
    assign_experiments_to_batch
from models import train_gpr_models, make_prediction
from multi_fidelity import train_multi_fidelity_models, compare_single_vs_multi, learning_curve, MIN_HIGH_POINTS, \
    MIN_LOW_POINTS
from visualization import create_scatter_plot, create_summary_stats, create_loo_plot, create_learning_curve_plot, \
    create_fidelity_plot
from utils import add_custom_css, validate_new_data_point
from auth import login_page, show_logout_button, show_user_management
from next_point import suggest_next_experiment, suggest_design_space_exploration

# Add custom CSS
add_custom_css()

# Initialize the database
init_db()

# Initialize session state for app functionality
if 'prediction' not in st.session_state:
    st.session_state.prediction = None
if 'sidebar_page' not in st.session_state:
    st.session_state.sidebar_page = "Data Explorer"
if "authenticated" not in st.session_state:
    st.session_state.authenticated = False
if "username" not in st.session_state:
    st.session_state.username = None
if "is_admin" not in st.session_state:
    st.session_state.is_admin = False
if "next_experiment_point" not in st.session_state:
    st.session_state.next_experiment_point = None
if "selected_suggestion_id" not in st.session_state:
    st.session_state.selected_suggestion_id = None
if "prefilled_from_suggestion" not in st.session_state:
    st.session_state.prefilled_from_suggestion = False
if "show_archived" not in st.session_state:
    st.session_state.show_archived = False

# Show the logout button in the sidebar
show_logout_button()

# Check authentication
if not login_page():
    st.stop()


PAGES = ["Data Explorer", "Predictions", "Next Experiment", "Model Comparison", "Add New Data",
         "Optimization History"]
SINGLE_BATCH = "Single batch"
MULTI_FIDELITY = "Multi-fidelity"
MODEL_TYPES = {SINGLE_BATCH: "single_batch", MULTI_FIDELITY: "multi_fidelity"}


def show_model_setup():
    """Sidebar controls choosing the model used by the Predictions and Next Experiment pages.

    Returns a dict with target_batch_id, low_batch_id (None for single batch), mode and batch names.
    """
    batches = get_batches()
    names = {int(i): name for i, name in zip(batches['id'], batches['name'])}
    counts = {int(i): int(n) for i, n in zip(batches['id'], batches['active_count'])}
    ids = list(names)

    # Initialize widget state before the widgets are created (no index= so callbacks can set it)
    if st.session_state.get('target_batch_id') not in ids:
        st.session_state.target_batch_id = ids[-1]
    others = [i for i in ids if i != st.session_state.target_batch_id]
    if st.session_state.get('model_mode') not in MODEL_TYPES or not others:
        st.session_state.model_mode = SINGLE_BATCH

    def batch_label(batch_id):
        return f"{names[batch_id]} ({counts[batch_id]} exp.)"

    st.sidebar.divider()
    st.sidebar.subheader("🧪 Model Setup")
    st.sidebar.selectbox("Target batch", ids, format_func=batch_label, key="target_batch_id",
                         help="Batch that predictions and suggestions are made for")
    others = [i for i in ids if i != st.session_state.target_batch_id]
    st.sidebar.radio("Model", list(MODEL_TYPES), key="model_mode", disabled=not others,
                     help="Single batch: GPR trained on the target batch only. "
                          "Multi-fidelity: a low-fidelity batch (many cheap experiments) informs "
                          "the target batch through a two-level AR1 model.")

    low_batch_id = None
    if not others:
        st.sidebar.caption("Create a second batch in Data Explorer to enable multi-fidelity.")
    elif st.session_state.model_mode == MULTI_FIDELITY:
        if st.session_state.get('low_batch_id') not in others:
            st.session_state.low_batch_id = others[0]
        st.sidebar.selectbox("Low-fidelity batch", others, format_func=batch_label, key="low_batch_id",
                             help="Cheap batch used as the low-fidelity level, e.g. a SiO2 proxy ink")
        low_batch_id = st.session_state.low_batch_id

    return {
        'mode': st.session_state.model_mode,
        'target_batch_id': st.session_state.target_batch_id,
        'target_batch_name': names[st.session_state.target_batch_id],
        'low_batch_id': low_batch_id,
        'low_batch_name': names.get(low_batch_id),
        'batch_names': names
    }


def model_label(setup):
    """Short description of the active model"""
    if setup['mode'] == MULTI_FIDELITY:
        return f"Multi-fidelity: {setup['low_batch_name']} → {setup['target_batch_name']}"
    return f"Single batch: {setup['target_batch_name']}"


def load_active_models(setup):
    """Train the model chosen in the sidebar.

    Returns (target_data, low_data, (width_model, height_model, info), error); low_data is None
    for the single-batch model and error is a message if training was not possible.
    """
    data = get_data(batch_id=setup['target_batch_id'])
    if setup['mode'] == MULTI_FIDELITY:
        low_data = get_data(batch_id=setup['low_batch_id'])
        width_model, height_model, info = train_multi_fidelity_models(low_data, data)
        return data, low_data, (width_model, height_model, info), info.get('error')

    result = train_gpr_models(data)
    if result is None or result[0] is None or result[1] is None:
        return data, None, result, "Failed to train models. Please check the data and try clearing the cache."
    return data, None, result, None


def use_batch_pair(low_batch_id, target_batch_id):
    """Callback: switch the sidebar model setup to multi-fidelity with the given batches"""
    st.session_state.target_batch_id = target_batch_id
    st.session_state.model_mode = MULTI_FIDELITY
    st.session_state.low_batch_id = low_batch_id


def show_prediction_results(prediction, heading):
    """Display prediction results with confidence intervals and model details"""
    st.subheader(heading)
    if prediction.get('model_label'):
        st.caption(f"Model: {prediction['model_label']}")

    result_col1, result_col2 = st.columns(2)

    for result_col, target, scale in ((result_col1, 'width', 10.0), (result_col2, 'height', 5.0)):
        with result_col:
            st.metric(f"Predicted Avg {target.title()}", f"{prediction[target]:.2f} mm")
            st.metric(f"{target.title()} Uncertainty", f"±{prediction[f'{target}_uncertainty']:.3f} mm")

            # Create a simple visualization with confidence interval
            value_range = (prediction[target] - prediction[f'{target}_uncertainty'],
                           prediction[target] + prediction[f'{target}_uncertainty'])
            st.markdown("**95% Confidence Interval:**")
            # Use a normalized progress bar (clamp to 0-1 range)
            st.progress(min(1.0, max(0.0, prediction[target] / scale)))  # Normalize to reasonable range
            st.markdown(f"**Range:** {value_range[0]:.2f} mm to {value_range[1]:.2f} mm")

    # Display model information
    with st.expander("Model Details"):
        for target in ('width', 'height'):
            st.subheader(f"{target.title()} Model")
            st.markdown("**Kernel:**")
            st.code(prediction[f'{target}_model_kernel'])
            st.markdown("**Hyperparameters:**")
            st.code(
                f"alpha: {prediction[f'{target}_model_alpha']:.10f} (noise level)\n"
                f"normalize_y: {prediction[f'{target}_model_normalize_y']}")

    # Add option to transfer these parameters to the "Add New Data" tab
    st.subheader("Use these parameters for a new experiment")
    st.button("Transfer to Add New Data", on_click=store_params_for_form)


# Function to store prediction parameters for add_data form
def store_params_for_form():
    st.session_state.stored_temp = st.session_state.temp_input
    st.session_state.stored_humidity = st.session_state.humidity_input
    st.session_state.stored_layer_count = st.session_state.layer_count_input
    st.session_state.stored_layer_height = st.session_state.layer_height_input
    st.session_state.stored_layer_width = st.session_state.layer_width_input
    st.session_state.stored_nozzle_speed = st.session_state.nozzle_speed_input
    st.session_state.stored_extrusion_multiplier = st.session_state.extrusion_multiplier_input
    st.session_state.stored_batch_id = st.session_state.target_batch_id
    st.session_state.show_add_data = True
    st.session_state.prefilled_from_prediction = True  # Flag to indicate source
    # Update sidebar selection
    st.session_state.sidebar_page = "Add New Data"


# Function to store parameters from next experiment suggestions with suggestion ID
def store_suggestion_params_for_form(suggestion_id):
    next_point = st.session_state.next_experiment_point
    st.session_state.stored_temp = next_point['temp']
    st.session_state.stored_humidity = next_point['humidity']
    st.session_state.stored_layer_count = next_point['layer_count']
    st.session_state.stored_layer_height = next_point['slicer_layer_height']
    st.session_state.stored_layer_width = next_point['slicer_layer_width']
    st.session_state.stored_nozzle_speed = next_point['slicer_nozzle_speed']
    st.session_state.stored_extrusion_multiplier = next_point['slicer_extrusion_multiplier']
    st.session_state.stored_batch_id = next_point.get('batch_id')
    st.session_state.selected_suggestion_id = suggestion_id
    st.session_state.prefilled_from_suggestion = True
    st.session_state.show_add_data = True
    st.session_state.sidebar_page = "Add New Data"


# Function to store parameters from optimization history with suggestion ID  
def store_history_suggestion_params_for_form(suggestion_data, suggestion_id):
    st.session_state.stored_temp = suggestion_data['temp']
    st.session_state.stored_humidity = suggestion_data['humidity']
    st.session_state.stored_layer_count = suggestion_data['layer_count']
    st.session_state.stored_layer_height = suggestion_data['slicer_layer_height']
    st.session_state.stored_layer_width = suggestion_data['slicer_layer_width']
    st.session_state.stored_nozzle_speed = suggestion_data['slicer_nozzle_speed']
    st.session_state.stored_extrusion_multiplier = suggestion_data['slicer_extrusion_multiplier']
    st.session_state.stored_batch_id = suggestion_data.get('batch_id')
    st.session_state.selected_suggestion_id = suggestion_id
    st.session_state.prefilled_from_suggestion = True
    st.session_state.show_add_data = True
    st.session_state.sidebar_page = "Add New Data"


# Add sidebar navigation - use the saved state for the default value
page = st.sidebar.radio("Navigation", PAGES,
                        index=PAGES.index(st.session_state.sidebar_page) if st.session_state.sidebar_page in PAGES else 0,
                        key="navigation")

# Model used by Predictions and Next Experiment
setup = show_model_setup()

# Add user management to bottom of sidebar
show_user_management()

# Handle page changes
if page != st.session_state.sidebar_page:
    st.session_state.sidebar_page = page
    st.rerun()

# Override page selection if we need to show Add New Data
if 'show_add_data' in st.session_state and st.session_state.show_add_data:
    page = "Add New Data"
    # Reset flag after navigation but keep sidebar visible
    st.session_state.show_add_data = False
    # Update the sidebar_page to match current page
    if st.session_state.sidebar_page != page:
        st.session_state.sidebar_page = page
        st.rerun()

# Display content based on selected tab
if page == "Data Explorer":
    st.header("Dataset")
    
    # Add controls row
    controls_col1, controls_col2, controls_col3 = st.columns([1, 1, 2])
    
    with controls_col1:
        # Add a button to clear cache and reload data if there are issues
        if st.button("🔄 Clear Cache & Reload Data", help="Use this if you're experiencing data issues"):
            st.cache_resource.clear()
            st.rerun()
    
    with controls_col2:
        # Filter by batch
        explorer_batch_id = st.selectbox(
            "Batch",
            [None] + list(setup['batch_names']),
            format_func=lambda i: "All batches" if i is None else setup['batch_names'][i],
            key="explorer_batch_id"
        )

    with controls_col3:
        # Toggle to show/hide archived records
        show_archived = st.checkbox(
            "Show archived records", 
            value=st.session_state.show_archived,
            help="Display archived experiments in the table (they won't be used for predictions)"
        )
        if show_archived != st.session_state.show_archived:
            st.session_state.show_archived = show_archived
            st.rerun()

    # Load data with archived filter
    full_data, display_data = get_data_for_display(include_archived=st.session_state.show_archived,
                                                   batch_id=explorer_batch_id)

    # Handle data and archiving
    if not full_data.empty:
        # Add archived indicator column to display
        if 'archived' in full_data.columns and st.session_state.show_archived:
            display_with_status = display_data.copy()
            # Insert status column at the beginning
            display_with_status.insert(0, 'Status', full_data['archived'].apply(lambda x: '📦 Archived' if x == 1 else '✓ Active'))
            st.dataframe(display_with_status, use_container_width=True)
        else:
            st.dataframe(display_data, use_container_width=True)

        # Add archive/unarchive functionality
        with st.expander("Archive/Unarchive Data Points"):
            # Create two tabs for archive and unarchive
            archive_tab, unarchive_tab = st.tabs(["📦 Archive", "📤 Unarchive"])
            
            with archive_tab:
                st.info("ℹ️ Archived records are hidden from predictions and visualizations but can be restored later.")
                
                # Get non-archived records only
                active_data = full_data[full_data['archived'] == 0] if 'archived' in full_data.columns else full_data
                
                if not active_data.empty:
                    # Simple numeric selector for row ID - but show more meaningful info
                    id_to_info = {}
                    for idx, row in active_data.iterrows():
                        row_id = row['id']
                        # Create a descriptive label for each row
                        info = f"Row {idx + 1}: Temp={row['temp']}°C, Width={row['width_1']:.2f}mm, Height={row['height_1']:.2f}mm"
                        id_to_info[row_id] = info

                    selected_id = st.selectbox(
                        "Select row to archive:",
                        options=list(id_to_info.keys()),
                        format_func=lambda x: id_to_info[x],
                        key="archive_selectbox"
                    )

                    if st.button("Archive Selected Row", type="primary", key="archive_button"):
                        if archive_data_point(selected_id):
                            st.success(f"Successfully archived row")
                            # Clear the prediction if it exists, as the data has changed
                            if 'prediction' in st.session_state:
                                st.session_state.prediction = None
                            # Rerun the app to refresh the data
                            st.rerun()
                        else:
                            st.error(f"Failed to archive row")
                else:
                    st.info("No active records to archive.")
            
            with unarchive_tab:
                st.info("ℹ️ Restore archived records to make them available for predictions and visualizations.")
                
                # Get archived records only
                archived_data = full_data[full_data['archived'] == 1] if 'archived' in full_data.columns else pd.DataFrame()
                
                if not archived_data.empty:
                    # Simple numeric selector for row ID - but show more meaningful info
                    id_to_info = {}
                    for idx, row in archived_data.iterrows():
                        row_id = row['id']
                        # Create a descriptive label for each row
                        info = f"Row {idx + 1}: Temp={row['temp']}°C, Width={row['width_1']:.2f}mm, Height={row['height_1']:.2f}mm"
                        id_to_info[row_id] = info

                    selected_id = st.selectbox(
                        "Select row to unarchive:",
                        options=list(id_to_info.keys()),
                        format_func=lambda x: id_to_info[x],
                        key="unarchive_selectbox"
                    )

                    if st.button("Unarchive Selected Row", type="primary", key="unarchive_button"):
                        if unarchive_data_point(selected_id):
                            st.success(f"Successfully unarchived row")
                            # Clear the prediction if it exists, as the data has changed
                            if 'prediction' in st.session_state:
                                st.session_state.prediction = None
                            # Rerun the app to refresh the data
                            st.rerun()
                        else:
                            st.error(f"Failed to unarchive row")
                else:
                    st.info("No archived records to restore. Archive some records first to see them here.")
    else:
        st.info("No data available. Add data points to see the dataset.")

    # Batch management - batches group experiments printed with the same ink
    with st.expander("Manage Batches"):
        st.info("ℹ️ A batch groups experiments printed with the same ink (material, powder, particle size). "
                "Models are trained within the target batch, or across two batches with multi-fidelity.")
        batches = get_batches()
        st.dataframe(
            batches.rename(columns={'name': 'Name', 'description': 'Description', 'created_at': 'Created',
                                    'active_count': 'Active', 'archived_count': 'Archived'}).drop(columns='id'),
            use_container_width=True, hide_index=True
        )

        create_tab, edit_tab, move_tab = st.tabs(["➕ New Batch", "✏️ Edit Batch", "↔️ Move Experiments"])

        with create_tab:
            with st.form("new_batch_form", clear_on_submit=True):
                new_batch_name = st.text_input("Name", placeholder="e.g. MoSi2, d50 = 2 µm")
                new_batch_description = st.text_area("Description (optional)",
                                                     placeholder="Material, powder supplier, particle size, binder...")
                if st.form_submit_button("Create Batch", type="primary"):
                    try:
                        add_batch(new_batch_name, new_batch_description or None)
                        st.success(f"Created batch '{new_batch_name.strip()}'")
                        st.rerun()
                    except ValueError as e:
                        st.error(str(e))

        with edit_tab:
            edit_batch_id = st.selectbox("Batch to edit", list(setup['batch_names']),
                                         format_func=lambda i: setup['batch_names'][i], key="edit_batch_id")
            edit_row = batches[batches['id'] == edit_batch_id].iloc[0]
            with st.form("edit_batch_form"):
                edited_name = st.text_input("Name", value=edit_row['name'])
                edited_description = st.text_area("Description", value=edit_row['description'] or "")
                if st.form_submit_button("Save Changes", type="primary"):
                    try:
                        update_batch(edit_batch_id, edited_name, edited_description or None)
                        st.success("Batch updated")
                        st.rerun()
                    except ValueError as e:
                        st.error(str(e))

        with move_tab:
            if not full_data.empty:
                move_labels = {
                    row['id']: f"Row {idx + 1} [{row['batch']}]: Speed={row['slicer_nozzle_speed']}, "
                               f"Mult={row['slicer_extrusion_multiplier']}, Width={row['width_1']:.2f}mm"
                    for idx, row in full_data.iterrows()
                }
                ids_to_move = st.multiselect("Experiments to move (from the table above):", list(move_labels),
                                             format_func=lambda i: move_labels[i], key="move_ids")
                move_destination = st.selectbox("Destination batch", list(setup['batch_names']),
                                                format_func=lambda i: setup['batch_names'][i], key="move_destination")
                if st.button("Move Experiments", type="primary", disabled=not ids_to_move):
                    moved = assign_experiments_to_batch(ids_to_move, move_destination)
                    st.success(f"Moved {moved} experiment(s) to '{setup['batch_names'][move_destination]}'")
                    st.session_state.prediction = None
                    st.rerun()
            else:
                st.info("No experiments in the current view.")

    # Display data summary (only for active records)
    st.header("Data Summary (Active Records Only)")
    active_data = full_data[full_data['archived'] == 0] if 'archived' in full_data.columns and not full_data.empty else full_data
    if not active_data.empty:
        stats = create_summary_stats(active_data)

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Records", stats['count'])
        with col2:
            st.metric("Avg Width", f"{stats['avg_width']:.2f} mm")
        with col3:
            st.metric("Avg Height", f"{stats['avg_height']:.2f} mm")
        with col4:
            st.metric("Avg Temperature", f"{stats['avg_temp']:.1f} °C")

        # Visualization section
        st.header("Data Visualization (Active Records Only)")
        batch_color = "batch" if explorer_batch_id is None else None

        viz_col1, viz_col2 = st.columns(2)

        with viz_col1:
            # Width vs Temperature scatter plot
            st.plotly_chart(
                create_scatter_plot(active_data, "temp", "width_1", "Width vs Temperature", color=batch_color),
                use_container_width=True
            )

        with viz_col2:
            # Height vs Temperature scatter plot
            st.plotly_chart(
                create_scatter_plot(active_data, "temp", "height_1", "Height vs Temperature", color=batch_color),
                use_container_width=True
            )

        # Additional visualizations
        viz_col3, viz_col4 = st.columns(2)

        with viz_col3:
            # Width vs Extrusion Multiplier
            st.plotly_chart(
                create_scatter_plot(
                    full_data,
                    "slicer_extrusion_multiplier",
                    "width_1",
                    "Width vs Extrusion Multiplier",
                    color=batch_color
                ),
                use_container_width=True
            )

        with viz_col4:
            # Height vs Extrusion Multiplier
            st.plotly_chart(
                create_scatter_plot(
                    full_data,
                    "slicer_extrusion_multiplier",
                    "height_1",
                    "Height vs Extrusion Multiplier",
                    color=batch_color
                ),
                use_container_width=True
            )

elif page == "Predictions":
    st.header("Gaussian Process Regression Predictions")
    st.caption(f"Model: **{model_label(setup)}** (change in the sidebar)")
    
    # Add a button to clear cache and reload data if there are issues
    if st.button("🔄 Clear Model Cache & Reload", help="Use this if you're experiencing model training issues"):
        st.cache_resource.clear()
        st.cache_data.clear()
        st.rerun()

    # Load data of the target batch - use the full data with IDs for model training
    data = get_data(batch_id=setup['target_batch_id'])

    if not data.empty:
        st.success(f"Loaded {len(data)} records of batch '{setup['target_batch_name']}' for training")
        
        # Display data summary
        st.write("**Data Overview:**")
        st.write(f"- Total records: {len(data)}")
        st.write(f"- Columns: {list(data.columns)}")
        
        # Check for required columns
        required_cols = ['temp', 'humidity', 'slicer_layer_height', 'slicer_layer_width', 
                        'slicer_nozzle_speed', 'slicer_extrusion_multiplier',
                        'height_1', 'height_2', 'height_3', 'width_1', 'width_2', 'width_3']
        missing_cols = [col for col in required_cols if col not in data.columns]
        if missing_cols:
            st.error(f"Missing required columns: {missing_cols}")
            st.stop()
        
        # Check layer_count column
        if 'layer_count' not in data.columns:
            st.warning("layer_count column missing, will use default value 1")
        else:
            layer_counts = data['layer_count'].value_counts().sort_index()
            st.write(f"**Layer count distribution:** {dict(layer_counts)}")
        
        try:
            # Train models with CV evaluation
            data, low_data, (width_model, height_model, cv_metrics), error = load_active_models(setup)
            comparison = compare_single_vs_multi(low_data, data) if low_data is not None and not error else None
        except Exception as e:
            st.error(f"Error training models: {str(e)}")
            st.write("Try clearing the cache and reloading the data.")
            st.stop()

        if error:
            st.error(error)
            st.stop()

        if low_data is None:
            # Display cross-validation metrics
            if cv_metrics['n_folds'] == cv_metrics['n_samples']:
                st.subheader("📊 Model Performance (Leave-One-Out Cross-Validation)")
            else:
                st.subheader(f"📊 Model Performance ({cv_metrics['n_folds']}-Fold Cross-Validation)")

            metric_col1, metric_col2 = st.columns(2)

            for metric_col, target in ((metric_col1, 'width'), (metric_col2, 'height')):
                with metric_col:
                    st.markdown(f"**{target.title()} Prediction Model**")
                    st.metric(
                        "Mean Absolute Error (MAE)",
                        f"{cv_metrics[target]['mae_mean']:.4f} mm",
                        delta=f"±{cv_metrics[target]['mae_std']:.4f} mm",
                        delta_color="off"
                    )
                    st.metric(
                        "R² Score",
                        f"{cv_metrics[target]['r2_mean']:.4f}",
                        delta=f"±{cv_metrics[target]['r2_std']:.4f}",
                        delta_color="off"
                    )

            st.info(
                f"📝 **Evaluation Details:** Performance evaluated using {cv_metrics['n_folds']}-fold "
                f"cross-validation on {cv_metrics['n_samples']} samples. "
                f"MAE represents average prediction error in mm. R² represents proportion of variance explained (0-1, higher is better)."
            )
        else:
            st.subheader("📊 Multi-Fidelity Model")
            st.write(f"- Low-fidelity batch **{setup['low_batch_name']}**: {cv_metrics['n_low']} experiments")
            st.write(f"- Target batch **{setup['target_batch_name']}**: {cv_metrics['n_high']} experiments")

            metric_col1, metric_col2 = st.columns(2)
            for metric_col, target in ((metric_col1, 'width'), (metric_col2, 'height')):
                target_metrics = comparison[target]['metrics']
                with metric_col:
                    st.markdown(f"**{target.title()} Prediction Model**")
                    st.metric("Scale factor ρ", f"{cv_metrics['rho'][target]:.3f}",
                              help="f_target(x) = ρ · f_low(x) + δ(x). ρ near 0: the low batch carries "
                                   "little information about the target batch.")
                    st.metric(
                        "Leave-one-out MAE",
                        f"{target_metrics['multi']['mae']:.4f} mm",
                        delta=f"{target_metrics['multi']['mae'] - target_metrics['single']['mae']:+.4f} mm "
                              f"vs single batch",
                        delta_color="inverse"
                    )

            st.info(
                "📝 **Evaluation Details:** Leave-one-out over the target batch. In each fold the held-out "
                "target experiment is excluded; the multi-fidelity model always keeps the full low-fidelity "
                "batch. See **Model Comparison** for interval coverage, plots and the learning curve."
            )

        # Input ranges cover both batches for the multi-fidelity model
        range_data = data if low_data is None else pd.concat([low_data, data])

        # Prediction form
        st.subheader("Enter Parameters")

        col1, col2 = st.columns(2)

        with col1:
            temp = st.number_input("Temperature (°C)",
                                   min_value=float(range_data['temp'].min() - 1),
                                   max_value=float(range_data['temp'].max() + 1),
                                   value=float(data['temp'].mean()),
                                   step=0.1,
                                   format="%.1f",
                                   key="temp_input")

            humidity = st.number_input("Humidity (%)",
                                       min_value=float(range_data['humidity'].min() - 5),
                                       max_value=float(range_data['humidity'].max() + 5),
                                       value=float(data['humidity'].mean()),
                                       step=1.0,
                                       format="%.1f",
                                       key="humidity_input")

            layer_count = st.number_input("Layer Count",
                                         min_value=int(range_data['layer_count'].min()),
                                         max_value=int(range_data['layer_count'].max()),
                                         value=int(data['layer_count'].mean()),
                                         step=1,
                                         format="%d",
                                         key="layer_count_input")

            slicer_layer_height = st.number_input("Slicer Layer Height",
                                                  min_value=float(range_data['slicer_layer_height'].min() - 0.1),
                                                  max_value=float(range_data['slicer_layer_height'].max() + 0.1),
                                                  value=float(data['slicer_layer_height'].mean()),
                                                  step=0.1,
                                                  format="%.1f",
                                                  key="layer_height_input")

        with col2:
            slicer_layer_width = st.number_input("Slicer Layer Width",
                                                 min_value=float(range_data['slicer_layer_width'].min() - 0.1),
                                                 max_value=float(range_data['slicer_layer_width'].max() + 0.1),
                                                 value=float(data['slicer_layer_width'].mean()),
                                                 step=0.1,
                                                 format="%.1f",
                                                 key="layer_width_input")

            slicer_nozzle_speed = st.number_input("Slicer Nozzle Speed",
                                                  min_value=float(range_data['slicer_nozzle_speed'].min() - 1),
                                                  max_value=float(range_data['slicer_nozzle_speed'].max() + 1),
                                                  value=float(data['slicer_nozzle_speed'].mean()),
                                                  step=1.0,
                                                  format="%.1f",
                                                  key="nozzle_speed_input")

            slicer_extrusion_multiplier = st.number_input("Extrusion Multiplier",
                                                          min_value=float(
                                                              range_data['slicer_extrusion_multiplier'].min() - 0.1),
                                                          max_value=float(
                                                              range_data['slicer_extrusion_multiplier'].max() + 0.1),
                                                          value=float(data['slicer_extrusion_multiplier'].mean()),
                                                          step=0.01,
                                                          format="%.2f",
                                                          key="extrusion_multiplier_input")

        # Parameters for prediction
        params = {
            'temp': temp,
            'humidity': humidity,
            'layer_count': layer_count,
            'slicer_layer_height': slicer_layer_height,
            'slicer_layer_width': slicer_layer_width,
            'slicer_nozzle_speed': slicer_nozzle_speed,
            'slicer_extrusion_multiplier': slicer_extrusion_multiplier
        }

        # Button to make prediction
        if st.button("Calculate Prediction"):
            # Make prediction
            prediction = make_prediction(params, (width_model, height_model, cv_metrics))
            prediction['model_label'] = model_label(setup)

            # Store prediction in session state
            st.session_state.prediction = prediction

            show_prediction_results(prediction, "Prediction Results")

        # Display previous prediction if available and button wasn't pressed
        elif st.session_state.prediction is not None:
            show_prediction_results(st.session_state.prediction, "Previous Prediction Results")
    else:
        st.info(f"No data in batch '{setup['target_batch_name']}'. Add data points to make predictions.")

elif page == "Next Experiment":
    st.header("Next Experiment Suggestion")
    st.caption(f"Model: **{model_label(setup)}** — suggestions are for batch "
               f"**{setup['target_batch_name']}** (change in the sidebar)")

    # Load data of the target batch
    data = get_data(batch_id=setup['target_batch_id'])

    if not data.empty:
        # Train models if we haven't already
        data, low_data, (width_model, height_model, cv_metrics), error = load_active_models(setup)
        if error:
            st.error(error)
            st.stop()
        suggestion_kwargs = {
            'batch_id': setup['target_batch_id'],
            'low_fidelity_batch_id': setup['low_batch_id'],
            'model_type': MODEL_TYPES[setup['mode']]
        }

        # Explanation
        st.markdown("""
        This tab uses Bayesian optimization to suggest the next experiment point that will 
        help minimize the difference between your slicer settings and the actual printed dimensions.

        **Two optimization approaches:**
        - **Single Point**: Pure dimension matching - finds parameters with best predicted accuracy
        - **Design Space Exploration**: Balances accuracy with exploration and diversity for comprehensive space coverage
        """)

        # Options for suggestion
        st.subheader("Suggestion Options")

        suggestion_type = st.radio(
            "Suggestion approach:",
            ["Optimal Dimension Matching (single point) - Pure accuracy focus", 
             "Design Space Exploration (multiple points) - Balanced accuracy & exploration"]
        )
        
        # Target dimension inputs
        st.subheader("Target Dimensions")
        st.info("💡 Specify your target dimensions. The optimizer will find parameters that best achieve these targets.")
        
        target_col1, target_col2 = st.columns(2)
        with target_col1:
            target_height = st.number_input(
                "Target Height (mm per layer)",
                min_value=0.1,
                max_value=5.0,
                value=1.2,
                step=0.1,
                format="%.1f",
                help="Target height for each layer (e.g., 1.2mm if you want 80% of 1.5mm slicer setting)",
                key="target_height_input"
            )
        
        with target_col2:
            target_width = st.number_input(
                "Target Width (mm)",
                min_value=0.1,
                max_value=10.0,
                value=2.0,
                step=0.1,
                format="%.1f",
                help="Target width (e.g., 2.0mm to match slicer setting)",
                key="target_width_input"
            )

        if suggestion_type.startswith("Optimal Dimension Matching"):
            # Button to generate suggestion
            if st.button("Find Best Dimension Match"):
                with st.spinner("Finding parameters with best predicted dimension matching..."):
                    next_point = suggest_next_experiment(
                        data, (width_model, height_model), 
                        store_suggestion=True, 
                        suggestion_type="single_point",
                        target_height=target_height,
                        target_width=target_width,
                        **suggestion_kwargs
                    )
                    next_point['batch_id'] = setup['target_batch_id']
                    next_point['model_label'] = model_label(setup)
                    st.session_state.next_experiment_point = next_point
        else:
            # Multiple point suggestion
            num_points = st.slider("Number of suggestions:", min_value=2, max_value=10, value=5)

            if st.button("Generate Suggestions"):
                with st.spinner(f"Finding {num_points} diverse experiment points..."):
                    next_points = suggest_design_space_exploration(
                        data, (width_model, height_model), n_points=num_points,
                        target_height=target_height,
                        target_width=target_width,
                        **suggestion_kwargs
                    )
                    for point in next_points:
                        point['batch_id'] = setup['target_batch_id']
                        point['model_label'] = model_label(setup)
                    st.session_state.next_experiment_points = next_points

        # Display suggestion if available
        if suggestion_type.startswith("Optimal Dimension Matching") and st.session_state.next_experiment_point is not None:
            st.subheader("Best Dimension Matching Parameters")
            st.info("💡 These parameters are optimized purely for best dimension accuracy (no exploration bias)")

            next_point = st.session_state.next_experiment_point
            if next_point.get('model_label'):
                st.caption(f"Generated with: {next_point['model_label']}")

            # Create columns for parameter display
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Temperature", f"{next_point['temp']:.1f} °C")
                st.metric("Humidity", f"{next_point['humidity']:.2f}")
            with col2:
                st.metric("Layer Count", f"{next_point['layer_count']}")
                st.metric("Layer Height", f"{next_point['slicer_layer_height']:.2f}")
            with col3:
                st.metric("Layer Width", f"{next_point['slicer_layer_width']:.2f}")
                st.metric("Nozzle Speed", f"{next_point['slicer_nozzle_speed']:.2f}")
                st.metric("Extrusion Multiplier", f"{next_point['slicer_extrusion_multiplier']:.2f}")

            # Display prediction for this point
            st.subheader("Predicted Outcome")
            pred_col1, pred_col2 = st.columns(2)

            with pred_col1:
                st.metric("Predicted Width", f"{next_point['predicted_width']:.2f} mm")
                st.metric("Width Mismatch", f"{next_point['width_mismatch']:.3f} mm")

            with pred_col2:
                st.metric("Predicted Height", f"{next_point['predicted_height']:.2f} mm")
                st.metric("Height Mismatch", f"{next_point['height_mismatch']:.3f} mm")

            st.info(f"Total dimension mismatch: {next_point['total_mismatch']:.3f} mm")

            # Add visual comparison of target vs predicted dimensions
            st.subheader("Dimension Comparison")
            
            # Get target values from the suggestion (if stored) or calculate from slicer settings
            if next_point.get('target_height') is not None:
                target_height_per_layer = next_point['target_height']
                target_total_height = target_height_per_layer * next_point['layer_count']
            else:
                # Fallback for old suggestions without stored targets
                target_total_height = next_point['slicer_layer_height'] * next_point['layer_count']
                target_height_per_layer = next_point['slicer_layer_height']
            
            if next_point.get('target_width') is not None:
                target_width_value = next_point['target_width']
            else:
                # Fallback for old suggestions without stored targets
                target_width_value = next_point['slicer_layer_width']

            # Calculate percentage match for height and width
            height_match = 100 * (1 - next_point['height_mismatch'] / target_total_height) if target_total_height > 0 else 0
            width_match = 100 * (1 - next_point['width_mismatch'] / target_width_value) if target_width_value > 0 else 0

            # Ensure percentages are within reasonable bounds
            height_match = max(0, min(100, height_match))
            width_match = max(0, min(100, width_match))

            # Display match percentages
            match_col1, match_col2 = st.columns(2)
            with match_col1:
                st.metric("Height Match", f"{height_match:.1f}%")
                st.text(f"Target Total Height: {target_total_height:.2f} mm")
                st.text(f"({target_height_per_layer:.2f} mm × {next_point['layer_count']} layers)")
                st.text(f"Predicted: {next_point['predicted_height']:.2f} mm")
                st.progress(height_match / 100)

            with match_col2:
                st.metric("Width Match", f"{width_match:.1f}%")
                st.text(f"Target Width: {target_width_value:.2f} mm")
                st.text(f"Predicted: {next_point['predicted_width']:.2f} mm")
                st.progress(width_match / 100)

            # Add button to use these parameters for a new experiment
            if st.button("Use These Parameters"):
                suggestion_id = next_point.get('suggestion_id')
                
                # Store parameters in session state with suggestion ID
                store_suggestion_params_for_form(suggestion_id)
                st.rerun()

        elif suggestion_type.startswith("Design Space Exploration") and hasattr(st.session_state, 'next_experiment_points'):
            st.subheader("Suggested Experiments")
            if st.session_state.next_experiment_points and st.session_state.next_experiment_points[0].get('model_label'):
                st.caption(f"Generated with: {st.session_state.next_experiment_points[0]['model_label']}")

            # Create tabs for each suggestion
            suggestion_tabs = st.tabs(
                [f"Suggestion {i + 1}" for i in range(len(st.session_state.next_experiment_points))])

            for i, (tab, point) in enumerate(zip(suggestion_tabs, st.session_state.next_experiment_points)):
                with tab:
                    # Parameters
                    param_col1, param_col2, param_col3 = st.columns(3)
                    with param_col1:
                        st.metric("Temperature", f"{point['temp']:.1f} °C")
                        st.metric("Humidity", f"{point['humidity']:.2f}")
                    with param_col2:
                        st.metric("Layer Count", f"{point['layer_count']}")
                        st.metric("Layer Height", f"{point['slicer_layer_height']:.1f}")
                    with param_col3:
                        st.metric("Layer Width", f"{point['slicer_layer_width']:.1f}")
                        st.metric("Nozzle Speed", f"{point['slicer_nozzle_speed']:.1f}")
                        st.metric("Extrusion Multiplier", f"{point['slicer_extrusion_multiplier']:.2f}")

                    # Predictions
                    st.divider()
                    pred_col1, pred_col2 = st.columns(2)

                    with pred_col1:
                        st.metric("Predicted Width", f"{point['predicted_width']:.2f} mm")
                        st.metric("Width Mismatch", f"{point['width_mismatch']:.3f} mm")

                    with pred_col2:
                        st.metric("Predicted Height", f"{point['predicted_height']:.2f} mm")
                        st.metric("Height Mismatch", f"{point['height_mismatch']:.3f} mm")

                    st.info(f"Total dimension mismatch: {point['total_mismatch']:.3f} mm")

                    # Calculate expected total dimensions and percentage match
                    expected_total_height = point['slicer_layer_height'] * point['layer_count']
                    expected_width = point['slicer_layer_width']
                    height_match = 100 * (1 - point['height_mismatch'] / expected_total_height)
                    width_match = 100 * (1 - point['width_mismatch'] / expected_width)

                    # Ensure percentages are within reasonable bounds
                    height_match = max(0, min(100, height_match))
                    width_match = max(0, min(100, width_match))

                    # Display match percentages
                    match_col1, match_col2 = st.columns(2)
                    with match_col1:
                        st.metric("Height Match", f"{height_match:.1f}%")
                        st.text(f"Target Total: {expected_total_height:.2f} mm")
                        st.text(f"({point['slicer_layer_height']:.2f} × {point['layer_count']} layers)")
                        st.text(f"Predicted: {point['predicted_height']:.2f} mm")
                        st.progress(height_match / 100)

                    with match_col2:
                        st.metric("Width Match", f"{width_match:.1f}%")
                        st.text(f"Target: {expected_width:.2f} mm")
                        st.text(f"Predicted: {point['predicted_width']:.2f} mm")
                        st.progress(width_match / 100)

                    # Use parameters button
                    if st.button(f"Use Parameters {i + 1}", key=f"use_params_{i}"):
                        # Store parameters in session state with suggestion ID
                        store_history_suggestion_params_for_form(point, point.get('suggestion_id'))
                        st.rerun()
    else:
        st.info(f"No data in batch '{setup['target_batch_name']}'. Add data points to generate experiment suggestions.")

elif page == "Model Comparison":
    st.header("Single Batch vs Multi-Fidelity")
    st.markdown(f"""
    Checks whether a cheap **low-fidelity batch** (e.g. SiO₂) improves predictions for an expensive
    **target batch** (e.g. MoSi₂), compared with a model trained on the target batch alone.

    - **Single batch**: GPR trained on the target batch only
    - **Multi-fidelity**: two-level AR1 model, `f_target(x) = ρ · f_low(x) + δ(x)` — a GPR on the low batch,
      plus a scale factor ρ and a discrepancy GPR δ learned from the target batch

    Both are evaluated with **leave-one-out over the target batch**: each target experiment is held out in turn,
    the multi-fidelity model always keeps the full low batch. Requires at least {MIN_HIGH_POINTS} target and
    {MIN_LOW_POINTS} low-fidelity experiments.
    """)

    batch_names = setup['batch_names']
    if len(batch_names) < 2:
        st.info("Only one batch exists. Create a second batch in **Data Explorer → Manage Batches** to compare.")
        st.stop()

    batch_ids = list(batch_names)
    pair_col1, pair_col2 = st.columns(2)
    with pair_col1:
        default_low = setup['low_batch_id'] if setup['low_batch_id'] is not None else \
            next(i for i in batch_ids if i != setup['target_batch_id'])
        compare_low_id = st.selectbox("Low-fidelity batch (cheap)", batch_ids, index=batch_ids.index(default_low),
                                      format_func=lambda i: batch_names[i], key="compare_low_id")
    with pair_col2:
        compare_high_id = st.selectbox("Target batch (expensive)", batch_ids,
                                       index=batch_ids.index(setup['target_batch_id']),
                                       format_func=lambda i: batch_names[i], key="compare_high_id")

    if compare_low_id == compare_high_id:
        st.warning("Select two different batches.")
        st.stop()

    low_data = get_data(batch_id=compare_low_id)
    high_data = get_data(batch_id=compare_high_id)
    comparison = compare_single_vs_multi(low_data, high_data)
    if 'error' in comparison:
        st.warning(comparison['error'])
        st.stop()

    st.caption(f"{comparison['n_low']} low-fidelity and {comparison['n_high']} target experiments")

    # Overall recommendation
    verdicts = {target: comparison[target]['verdict'] for target in ('width', 'height')}
    if all(v == 'multi' for v in verdicts.values()):
        st.success("✅ **Multi-fidelity is better for both width and height.** "
                   f"The low-fidelity batch '{batch_names[compare_low_id]}' improves the predictions.")
    elif any(v == 'single' for v in verdicts.values()):
        worse = ', '.join(t for t, v in verdicts.items() if v == 'single')
        st.error(f"⚠️ **Negative transfer for {worse}:** the single-batch model is better. "
                 "The low-fidelity batch does not behave like the target batch in this respect.")
    elif any(v == 'multi' for v in verdicts.values()):
        better = ', '.join(t for t, v in verdicts.items() if v == 'multi')
        st.info(f"Multi-fidelity is better for {better}; no clear difference for the other target.")
    else:
        st.info("No clear difference between the two models (MAE within 10%). "
                "With this few target experiments, treat small differences as a tie.")

    is_active_pair = (setup['mode'] == MULTI_FIDELITY and setup['low_batch_id'] == compare_low_id
                      and setup['target_batch_id'] == compare_high_id)
    if not is_active_pair:
        st.button("Use multi-fidelity with these batches", on_click=use_batch_pair,
                  args=(compare_low_id, compare_high_id),
                  help="Switches the sidebar model setup, used by Predictions and Next Experiment")

    metric_names = {
        'mae': 'MAE (mm)',
        'rmse': 'RMSE (mm)',
        'r2': 'R²',
        'coverage_95': '95% interval coverage',
        'ci_half_width': 'Mean 95% interval half-width (mm)',
        'nlpd': 'NLPD (lower is better)'
    }
    verdict_text = {'multi': 'Multi-fidelity better', 'single': 'Single batch better', 'tie': 'No clear difference'}

    result_col1, result_col2 = st.columns(2)
    for result_col, target in ((result_col1, 'width'), (result_col2, 'height')):
        target_result = comparison[target]
        with result_col:
            st.subheader(target.title())
            st.metric("Scale factor ρ", f"{target_result['rho']:.3f}", help=(
                "Fitted on all target experiments. ρ ≈ 1: the batches respond alike; "
                "ρ far from 1: proportional difference; ρ ≈ 0: the low batch carries little information."))
            st.markdown(f"**Verdict:** {verdict_text[target_result['verdict']]}")
            metrics_table = pd.DataFrame({
                'Metric': list(metric_names.values()),
                'Single batch': [target_result['metrics']['single'][k] for k in metric_names],
                'Multi-fidelity': [target_result['metrics']['multi'][k] for k in metric_names]
            })
            st.dataframe(metrics_table.style.format(precision=3, na_rep='–'), use_container_width=True,
                         hide_index=True)
            st.plotly_chart(create_loo_plot(target_result, f"{target.title()}: leave-one-out predictions"),
                            use_container_width=True)
            st.plotly_chart(create_fidelity_plot(target_result, f"{target.title()}: target vs low-fidelity GP"),
                            use_container_width=True)

    with st.expander("How to read this"):
        st.markdown("""
        - **MAE / RMSE**: held-out prediction error on the target batch. The verdict requires a 10% MAE difference.
        - **95% interval coverage**: share of held-out experiments inside the predicted 95% interval. It should be
          close to 0.95 — multi-fidelity usually narrows the intervals, which only helps if coverage holds.
        - **NLPD**: negative log predictive density; rewards accurate predictions with honest uncertainty.
        - **Target vs low-fidelity GP**: each target experiment against the low-batch model's prediction at the
          same parameters. A roughly straight cloud supports the linear AR1 link; a curved or scattered cloud means
          the batches behave differently and multi-fidelity may not help.
        - With few target experiments, leave-one-out results are noisy — the learning curve below is more robust.
        """)

    st.subheader("Learning Curve")
    st.markdown("Test error vs number of target experiments used for training (random subsets, rest used for "
                "testing). Multi-fidelity typically helps most with few target experiments; the curves "
                "converge once the target batch alone is large enough.")
    pair_key = (compare_low_id, compare_high_id)
    if st.button("Compute Learning Curve"):
        st.session_state.learning_curve_pair = pair_key
    if st.session_state.get('learning_curve_pair') == pair_key:
        curves = learning_curve(low_data, high_data)
        curve_col1, curve_col2 = st.columns(2)
        for curve_col, target in ((curve_col1, 'width'), (curve_col2, 'height')):
            with curve_col:
                st.plotly_chart(create_learning_curve_plot(curves[target], f"{target.title()}: learning curve"),
                                use_container_width=True)

elif page == "Add New Data":
    st.header("Add New Data Point")
    
    # Show notification if parameters were transferred from another page
    if st.session_state.get('prefilled_from_prediction', False):
        st.success("✨ Parameters transferred from Predictions page")
        # Clear the flag after showing the message
        st.session_state.prefilled_from_prediction = False
    elif st.session_state.get('prefilled_from_suggestion', False):
        st.success("✨ Parameters transferred from suggestions")
        # Don't clear this flag as it's used elsewhere
    
    # Debug info (can be removed later)
    debug_enabled = st.checkbox("Show debug info", value=False, key="debug_checkbox")
    if debug_enabled:
        st.session_state.show_debug_info = True
        st.write("**Stored values in session state:**")
        st.write(f"- Temp: {st.session_state.get('stored_temp', 'Not set')}")
        st.write(f"- Humidity: {st.session_state.get('stored_humidity', 'Not set')}")
        st.write(f"- Layer Count: {st.session_state.get('stored_layer_count', 'Not set')}")
        st.write(f"- Layer Height: {st.session_state.get('stored_layer_height', 'Not set')}")
        st.write(f"- Layer Width: {st.session_state.get('stored_layer_width', 'Not set')}")
        st.write(f"- Nozzle Speed: {st.session_state.get('stored_nozzle_speed', 'Not set')}")
        st.write(f"- Extrusion Multiplier: {st.session_state.get('stored_extrusion_multiplier', 'Not set')}")
        st.write(f"- Batch: {st.session_state.get('stored_batch_id', 'Not set')}")
        
        # Manual clear button for testing
        if st.button("Clear stored parameters"):
            stored_params_to_clear = [
                'stored_temp', 'stored_humidity', 'stored_layer_count',
                'stored_layer_height', 'stored_layer_width', 'stored_nozzle_speed', 
                'stored_extrusion_multiplier', 'stored_batch_id', 'selected_suggestion_id', 
                'prefilled_from_suggestion', 'prefilled_from_prediction'
            ]
            for param in stored_params_to_clear:
                if param in st.session_state:
                    del st.session_state[param]
            st.rerun()
    else:
        st.session_state.show_debug_info = False

    # Get available suggestions for dropdown
    suggestions = get_suggested_experiments_for_dropdown()
    
    # Use parameters from stored values if available
    default_temp = st.session_state.get('stored_temp', 20.0)
    default_humidity = st.session_state.get('stored_humidity', 50.0)  # Default to 50%
    default_layer_count = st.session_state.get('stored_layer_count', 1)
    default_layer_height = st.session_state.get('stored_layer_height', 0.8)
    default_layer_width = st.session_state.get('stored_layer_width', 1.5)
    default_nozzle_speed = st.session_state.get('stored_nozzle_speed', 8.0)
    default_extrusion_multiplier = st.session_state.get('stored_extrusion_multiplier', 1.0)
    
    # Show calculated defaults in debug mode
    if st.session_state.get('show_debug_info', False):
        st.write("**Calculated default values:**")
        st.write(f"- Default Temp: {default_temp}")
        st.write(f"- Default Humidity: {default_humidity}")
        st.write(f"- Default Layer Count: {default_layer_count}")
        st.write(f"- Default Layer Height: {default_layer_height}")
        st.write(f"- Default Layer Width: {default_layer_width}")
        st.write(f"- Default Nozzle Speed: {default_nozzle_speed}")
        st.write(f"- Default Extrusion Multiplier: {default_extrusion_multiplier}")
    
    # Batch defaults to the one the parameters came from, otherwise the sidebar target batch
    default_batch_id = st.session_state.get('stored_batch_id') or setup['target_batch_id']

    # Determine default suggestion selection
    default_suggestion = st.session_state.get('selected_suggestion_id', None)

    # Form for adding new data
    with st.form("new_data_form"):
        # Suggestion selection dropdown
        if suggestions:
            st.subheader("Suggestion Reference (Optional)")
            suggestion_options = ["None - Manual Entry"] + [suggestions[sid]['label'] for sid in suggestions.keys()]
            suggestion_ids = [None] + list(suggestions.keys())
            
            # Find default index
            default_index = 0
            if default_suggestion and default_suggestion in suggestions:
                default_index = suggestion_ids.index(default_suggestion)
            
            selected_suggestion_option = st.selectbox(
                "Select a suggestion to prefill parameters (you can still modify them):",
                options=suggestion_options,
                index=default_index,
                key="suggestion_selectbox"
            )
            
            # Get the selected suggestion ID
            selected_suggestion_id = None if selected_suggestion_option == "None - Manual Entry" else suggestion_ids[suggestion_options.index(selected_suggestion_option)]
            
            # Update defaults if a suggestion is selected
            if selected_suggestion_id and selected_suggestion_id in suggestions:
                suggestion_data = suggestions[selected_suggestion_id]
                default_temp = suggestion_data['temp']
                default_humidity = suggestion_data['humidity']
                default_layer_count = suggestion_data['layer_count']
                default_layer_height = suggestion_data['slicer_layer_height']
                default_layer_width = suggestion_data['slicer_layer_width']
                default_nozzle_speed = suggestion_data['slicer_nozzle_speed']
                default_extrusion_multiplier = suggestion_data['slicer_extrusion_multiplier']
                default_batch_id = suggestion_data['batch_id'] or default_batch_id
        else:
            selected_suggestion_id = None

        batch_ids = list(setup['batch_names'])
        new_batch_id = st.selectbox(
            "Batch",
            batch_ids,
            index=batch_ids.index(int(default_batch_id)) if int(default_batch_id) in batch_ids else 0,
            format_func=lambda i: setup['batch_names'][i],
            help="Ink batch this experiment was printed with. Create batches in Data Explorer → Manage Batches.",
            key="form_batch_id"
        )
        
        # Create two columns for the form layout
        form_col1, form_col2 = st.columns(2)

        with form_col1:
            st.subheader("Measurements")
            height_1 = st.number_input("Height 1 (mm)", min_value=0.0, step=0.01, format="%.2f")
            height_2 = st.number_input("Height 2 (mm)", min_value=0.0, step=0.01, format="%.2f")
            height_3 = st.number_input("Height 3 (mm)", min_value=0.0, step=0.01, format="%.2f")
            width_1 = st.number_input("Width 1 (mm)", min_value=0.0, step=0.01, format="%.2f")
            width_2 = st.number_input("Width 2 (mm)", min_value=0.0, step=0.01, format="%.2f")
            width_3 = st.number_input("Width 3 (mm)", min_value=0.0, step=0.01, format="%.2f")

        with form_col2:
            st.subheader("Parameters")
            new_temp = st.number_input("Temperature (°C)", min_value=0.0, value=default_temp, step=0.1, format="%.1f",
                                       key="form_temp")
            new_humidity = st.number_input("Humidity (%)", min_value=1.0, max_value=100.0, value=default_humidity, step=1.0,
                                           format="%.1f", key="form_humidity")
            new_layer_count = st.number_input("Layer Count", min_value=1, max_value=10, value=default_layer_count,
                                             step=1, format="%d", key="form_layer_count")
            new_layer_height = st.number_input("Slicer Layer Height", min_value=0.0, value=default_layer_height,
                                               step=0.1, format="%.1f", key="form_layer_height")
            new_layer_width = st.number_input("Slicer Layer Width", min_value=0.0, value=default_layer_width, step=0.1,
                                              format="%.1f", key="form_layer_width")
            new_nozzle_speed = st.number_input("Slicer Nozzle Speed", min_value=0.0, value=default_nozzle_speed,
                                               step=1.0, format="%.1f", key="form_nozzle_speed")
            new_extrusion_multiplier = st.number_input("Extrusion Multiplier", min_value=0.0,
                                                       value=default_extrusion_multiplier, step=0.01, format="%.2f",
                                                       key="form_extrusion_multiplier")

        # Submit button
        submitted = st.form_submit_button("Add Data Point")

        if submitted:
            new_data_point = {
                'height_1': height_1,
                'height_2': height_2,
                'height_3': height_3,
                'width_1': width_1,
                'width_2': width_2,
                'width_3': width_3,
                'temp': new_temp,
                'humidity': new_humidity,
                'layer_count': new_layer_count,
                'slicer_layer_height': new_layer_height,
                'slicer_layer_width': new_layer_width,
                'slicer_nozzle_speed': new_nozzle_speed,
                'slicer_extrusion_multiplier': new_extrusion_multiplier,
                'suggestion_id': selected_suggestion_id,
                'batch_id': new_batch_id
            }

            # Validate the data point
            errors = validate_new_data_point(new_data_point)

            if errors:
                for error in errors:
                    st.error(error)
            else:
                # Add data to database
                add_data_point(new_data_point)

                # Clear any transferred parameters only after successful submission
                stored_params_to_clear = [
                    'stored_temp', 'stored_humidity', 'stored_layer_count',
                    'stored_layer_height', 'stored_layer_width', 'stored_nozzle_speed', 
                    'stored_extrusion_multiplier', 'stored_batch_id', 'selected_suggestion_id', 
                    'prefilled_from_suggestion', 'prefilled_from_prediction'
                ]
                
                for param in stored_params_to_clear:
                    if param in st.session_state:
                        del st.session_state[param]

                # Reset prediction in session state
                st.session_state.prediction = None

                # Show success message
                st.success("Data point added successfully!")

                # Refresh data display
                st.rerun()
        
elif page == "Optimization History":
    st.header("Bayesian Optimization History")
    
    # Get suggested experiments from the database
    suggested_df = get_suggested_experiments()
    
    if not suggested_df.empty:
        # Display summary statistics
        st.subheader("Summary Statistics")
        
        # Group by batch and dataset size to see how suggestions improved over time
        grouped = suggested_df.groupby(['batch_name', 'dataset_size']).agg({
            'total_mismatch': ['mean', 'min', 'std'],
            'id': 'count'
        }).reset_index()
        grouped.columns = ['batch', 'dataset_size', 'avg_mismatch', 'min_mismatch', 'std_mismatch', 'suggestion_count']
        
        # Display the summary table
        st.dataframe(grouped)
        
        # Display raw data with filters
        st.subheader("Suggested Experiments Data")
        
        # Add filters
        col0, col1, col2 = st.columns(3)
        with col0:
            batch_options = sorted(suggested_df['batch_name'].dropna().unique())
            selected_batch = st.selectbox(
                "Filter by Batch",
                options=["All"] + batch_options,
                index=0
            )

        with col1:
            dataset_sizes = sorted(suggested_df['dataset_size'].unique())
            selected_size = st.selectbox(
                "Filter by Dataset Size", 
                options=["All"] + dataset_sizes,
                index=0
            )
        
        with col2:
            suggestion_types = sorted(suggested_df['suggestion_type'].unique())
            selected_type = st.selectbox(
                "Filter by Suggestion Type", 
                options=["All"] + suggestion_types,
                index=0
            )
        
        # Apply filters
        filtered_df = suggested_df.copy()
        if selected_batch != "All":
            filtered_df = filtered_df[filtered_df['batch_name'] == selected_batch]

        if selected_size != "All":
            filtered_df = filtered_df[filtered_df['dataset_size'] == selected_size]
        
        if selected_type != "All":
            filtered_df = filtered_df[filtered_df['suggestion_type'] == selected_type]
        
        # Display the filtered data with integrated action buttons
        if not filtered_df.empty:
            st.subheader("Suggested Experiments Data")
            st.markdown("Each suggestion is displayed below with a 'Use' button to transfer parameters to 'Add New Data'.")
            
            # Create a container for each suggestion row
            for idx, (_, row) in enumerate(filtered_df.iterrows()):
                with st.container():
                    # Create columns: data display (wider) + action button (narrower)
                    data_col, action_col = st.columns([5, 1])
                    
                    with data_col:
                        # Display row data in a structured format
                        info_col1, info_col2, info_col3, info_col4 = st.columns(4)
                        
                        with info_col1:
                            st.write(f"**Suggestion #{row['id']}**")
                            st.write(f"📊 Dataset: {row['dataset_size']} records")
                            st.write(f"🔧 Type: {row['suggestion_type']}")
                            st.write(f"🧪 Batch: {row['batch_name']}")
                            if row.get('model_type') == 'multi_fidelity':
                                st.write(f"🔗 Multi-fidelity from: {row['low_fidelity_batch_name']}")
                            if pd.notna(row.get('timestamp')):
                                st.write(f"⏰ {row['timestamp'][:16]}")
                            # Display targets if available
                            if pd.notna(row.get('target_height')) and pd.notna(row.get('target_width')):
                                st.write(f"🎯 Targets: H={row['target_height']:.1f}mm, W={row['target_width']:.1f}mm")
                        
                        with info_col2:
                            st.write("**🌡️ Environment**")
                            st.write(f"Temp: {row['temp']:.1f}°C")
                            st.write(f"Humidity: {row['humidity']:.1f}%")
                        
                        with info_col3:
                            st.write("**⚙️ Slicer Settings**")
                            if 'layer_count' in row and pd.notna(row['layer_count']):
                                st.write(f"Layers: {int(row['layer_count'])}")
                            st.write(f"Height: {row['slicer_layer_height']:.1f}mm")
                            st.write(f"Width: {row['slicer_layer_width']:.1f}mm")
                            st.write(f"Speed: {row['slicer_nozzle_speed']:.1f}")
                            st.write(f"Multiplier: {row['slicer_extrusion_multiplier']:.2f}")
                        
                        with info_col4:
                            st.write("**📏 Predictions**")
                            st.write(f"Width: {row['predicted_width']:.2f}mm")
                            st.write(f"Height: {row['predicted_height']:.2f}mm")
                            st.write(f"📉 Mismatch: {row['total_mismatch']:.3f}mm")
                    
                    with action_col:
                        # Vertical centering with empty space
                        st.write("")
                        st.write("")
                        
                        # Action button for this row
                        button_key = f"use_suggestion_inline_{row['id']}"
                        if st.button(
                            "Use it", 
                            key=button_key, 
                            help="Transfer these parameters to 'Add New Data'",
                            type="primary",
                            use_container_width=True
                        ):
                            # Store parameters and navigate to Add New Data
                            store_history_suggestion_params_for_form(row.to_dict(), row['id'])
                            st.rerun()
                
                # Add a subtle separator between rows
                if idx < len(filtered_df) - 1:
                    st.divider()
        else:
            st.info("No suggestions match the selected filters.")
        
        # Allow export to CSV
        csv = filtered_df.to_csv(index=False)
        st.download_button(
            label="Download Data as CSV",
            data=csv,
            file_name="optimization_history.csv",
            mime="text/csv"
        )
    else:
        st.info("No optimization history available yet. Generate some experiment suggestions to see data here.")
