import numpy as np
import plotly.express as px
import plotly.graph_objects as go

MODEL_LABELS = {'single': 'Single batch', 'multi': 'Multi-fidelity'}
MODEL_COLORS = {'single': '#7f7f7f', 'multi': '#1f77b4'}


def create_scatter_plot(data, x_col, y_col, title, color=None):
    """Create a scatter plot for visualizing relationships between parameters

    Args:
        color: Optional column to color points by (e.g. 'batch')
    """
    fig = px.scatter(
        data, x=x_col, y=y_col,
        color=color,
        title=title,
        labels={
            x_col: x_col.replace('_', ' ').title(),
            y_col: y_col.replace('_', ' ').title()
        },
        opacity=0.7
    )

    fig.update_traces(marker=dict(size=10, line=dict(width=1, color='DarkSlateGrey')))

    # Adjust layout to prevent text overlap
    fig.update_layout(
        height=400,
        margin=dict(l=50, r=20, t=50, b=50),  # Increased bottom and left margins
        xaxis_title=x_col.replace('_', ' ').title(),
        yaxis_title=y_col.replace('_', ' ').title(),
        title_x=0.5,  # Center the title
        font=dict(size=12),  # Slightly larger font
        xaxis=dict(
            title_standoff=20,  # More space for x-axis title
            tickangle=-45 if len(x_col) > 10 else 0  # Angle tick labels if the column name is long
        ),
        yaxis=dict(
            title_standoff=20  # More space for y-axis title
        )
    )

    return fig


def create_summary_stats(data):
    """Return a dictionary containing summary statistics"""
    if data.empty:
        return None

    # Calculate average height and width for each row
    data['avg_height'] = (data['height_1'] + data['height_2'] + data['height_3']) / 3
    data['avg_width'] = (data['width_1'] + data['width_2'] + data['width_3']) / 3

    return {
        'count': len(data),
        'avg_width': data['avg_width'].mean(),
        'avg_height': data['avg_height'].mean(),
        'avg_temp': data['temp'].mean(),
        'min_width': data['avg_width'].min(),
        'max_width': data['avg_width'].max(),
        'min_height': data['avg_height'].min(),
        'max_height': data['avg_height'].max(),
        'min_temp': data['temp'].min(),
        'max_temp': data['temp'].max()
    }


def _comparison_layout(fig, title, x_title, y_title):
    fig.update_layout(
        title=title,
        title_x=0.5,
        height=400,
        margin=dict(l=50, r=20, t=50, b=50),
        xaxis_title=x_title,
        yaxis_title=y_title,
        legend=dict(orientation='h', yanchor='bottom', y=-0.35, x=0.5, xanchor='center'),
        font=dict(size=12)
    )
    return fig


def create_loo_plot(target_result, title):
    """Measured vs leave-one-out predicted values (with 95% intervals) for both models"""
    y_true = np.array(target_result['y_true'])
    fig = go.Figure()
    for name, prediction in target_result['predictions'].items():
        fig.add_trace(go.Scatter(
            x=y_true, y=prediction['mean'],
            mode='markers',
            name=MODEL_LABELS[name],
            marker=dict(size=10, color=MODEL_COLORS[name], line=dict(width=1, color='DarkSlateGrey')),
            error_y=dict(type='data', array=1.96 * np.array(prediction['std']), thickness=1)
        ))
    low, high = y_true.min(), y_true.max()
    pad = 0.1 * (high - low) if high > low else 0.1
    fig.add_trace(go.Scatter(
        x=[low - pad, high + pad], y=[low - pad, high + pad],
        mode='lines', name='Perfect prediction', line=dict(color='black', dash='dash', width=1)
    ))
    return _comparison_layout(fig, title, 'Measured (mm)', 'Predicted, held out (mm)')


def create_learning_curve_plot(curve, title):
    """Test MAE vs number of target-batch training points for both models"""
    fig = go.Figure()
    for name in ('single', 'multi'):
        fig.add_trace(go.Scatter(
            x=curve['sizes'], y=curve[name],
            mode='lines+markers', name=MODEL_LABELS[name],
            line=dict(color=MODEL_COLORS[name])
        ))
    fig.update_xaxes(dtick=1)
    return _comparison_layout(fig, title, 'Target-batch experiments used for training', 'Test MAE (mm)')


def create_fidelity_plot(target_result, title):
    """Target-batch measurements vs the low-fidelity GP prediction at the same parameters.

    A roughly straight cloud means the linear AR1 link (slope rho) is appropriate.
    """
    x = np.array(target_result['low_mean_at_high'])
    y = np.array(target_result['y_true'])
    rho = target_result['rho']
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x, y=y, mode='markers', name='Target-batch experiments',
        marker=dict(size=10, color=MODEL_COLORS['multi'], line=dict(width=1, color='DarkSlateGrey'))
    ))
    line_x = np.array([x.min(), x.max()])
    fig.add_trace(go.Scatter(
        x=line_x, y=y.mean() + rho * (line_x - x.mean()),
        mode='lines', name=f'Slope ρ = {rho:.2f}', line=dict(color='black', dash='dash', width=1)
    ))
    return _comparison_layout(fig, title, 'Low-fidelity GP prediction (mm)', 'Measured in target batch (mm)')
