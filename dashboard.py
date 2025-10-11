from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, GradientBoostingRegressor, RandomForestRegressor
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, mean_squared_error, r2_score, mean_absolute_error
from sklearn.model_selection import cross_val_score
from sklearn.datasets import load_iris, load_wine, load_breast_cancer
import warnings
import hashlib
import time
warnings.filterwarnings('ignore')

# Set page config
st.set_page_config(
    page_title="Advanced ML Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

def init_session_state():
    """Initialize session state variables"""
    if 'current_df' not in st.session_state:
        st.session_state.current_df = None
    if 'target_col' not in st.session_state:
        st.session_state.target_col = None

def validate_dataset(df):
    """Validate dataset"""
    if df is None or df.empty or len(df.columns) == 0:
        return False
    return True

# Custom CSS for dark theme styling
st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        color: #ffffff;
    }
    
    .css-1d391kg {
        background-color: #0f0f23 !important;
        border-right: 1px solid #2a2a3e;
    }
    
    .welcome-board {
        background: linear-gradient(135deg, rgba(79, 172, 254, 0.1) 0%, rgba(0, 242, 254, 0.1) 100%);
        border: 1px solid rgba(79, 172, 254, 0.3);
        border-radius: 15px;
        padding: 20px;
        margin: 20px 0;
        text-align: center;
        backdrop-filter: blur(10px);
    }
    
    .content-card {
        background-color: #1e1e3f;
        border-radius: 1rem;
        padding: 1.5rem;
        margin: 1rem 0;
        border: 1px solid #2a2a3e;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    
    .progress-circle {
        width: 120px;
        height: 120px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 2rem;
        font-weight: bold;
        margin: 1rem auto;
        position: relative;
    }
    
    .progress-green {
        background: conic-gradient(#00ff88 0deg, #00ff88 220deg, #2a2a3e 220deg);
    }
    
    .progress-blue {
        background: conic-gradient(#4facfe 0deg, #4facfe 187deg, #2a2a3e 187deg);
    }
    
    .progress-pink {
        background: conic-gradient(#ff6b9d 0deg, #ff6b9d 284deg, #2a2a3e 284deg);
    }
    
    .metric-value {
        font-size: 2rem;
        font-weight: bold;
        color: #4facfe;
    }
    
    .metric-label {
        color: #a0a0a0;
        font-size: 0.9rem;
    }
    
    .calendar-widget {
        background-color: #1e1e3f;
        border-radius: 1rem;
        padding: 1rem;
        border: 1px solid #2a2a3e;
    }
    
    .main .block-container {
        padding-top: 0rem !important;
        margin-top: 0rem !important;
    }
    
    /* Navigation bar styling */
    .nav-bar {
        background: linear-gradient(135deg, #2d3748 0%, #1a202c 100%);
        padding: 1rem 2rem;
        border-radius: 12px;
        margin-bottom: 2rem;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
        display: flex;
        align-items: center;
        justify-content: space-between;
    }
    
    .nav-logo {
        font-size: 1.5rem;
        font-weight: bold;
        color: #ffffff;
        letter-spacing: 1px;
    }
    
    .nav-links {
        display: flex;
        gap: 2rem;
        align-items: center;
    }
    
    .nav-link {
        color: #a0aec0;
        text-decoration: none;
        font-size: 1rem;
        transition: color 0.3s ease;
        cursor: pointer;
    }
    
    .nav-link:hover {
        color: #4facfe;
    }
    
    .nav-button {
        background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
        color: #000000;
        padding: 0.6rem 1.5rem;
        border-radius: 25px;
        border: none;
        font-weight: bold;
        cursor: pointer;
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    
    .nav-button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(79, 172, 254, 0.4);
    }
</style>
""", unsafe_allow_html=True)

def create_navbar():
    """Create navigation bar with advanced graphs toggle"""
    st.markdown('''
    <div class="nav-bar">
        <div class="nav-logo">ML DASHBOARD</div>
        <div class="nav-links">
            <span class="nav-link">Services</span>
            <span class="nav-link">Projects</span>
            <span class="nav-link">About</span>
        </div>
    </div>
    ''', unsafe_allow_html=True)
    
    # Advanced graphs toggle button row
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        show_advanced = st.toggle("📊 Advanced Graphs", value=False, key="nav_graphs_toggle", 
                                   help="Show/Hide advanced dashboard visualizations")
    
    return show_advanced

def load_builtin_dataset(dataset_name):
    """Load built-in datasets"""
    try:
        if dataset_name == "Iris":
            data = load_iris()
        elif dataset_name == "Wine":
            data = load_wine()
        elif dataset_name == "Breast Cancer":
            data = load_breast_cancer()
        else:
            return None, None
        
        df = pd.DataFrame(data.data, columns=data.feature_names)
        df['target'] = data.target
        return df, data.target_names
    except Exception as e:
        st.error(f"Error loading dataset: {str(e)}")
        return None, None

def create_advanced_plots(df, target_col=None):
    """Create advanced visualizations"""
    plots = {}
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    
    if len(numeric_cols) > 1:
        fig_corr = px.imshow(
            df[numeric_cols].corr(),
            title="Correlation Heatmap",
            color_continuous_scale="RdBu_r",
            aspect="auto"
        )
        plots['correlation'] = fig_corr
    
    if len(numeric_cols) > 0:
        cols_to_plot = numeric_cols[:4] if len(numeric_cols) > 4 else numeric_cols
        
        fig_dist = make_subplots(
            rows=2, cols=2,
            subplot_titles=cols_to_plot[:4],
            specs=[[{"secondary_y": False}] * 2] * 2
        )
        
        for i, col in enumerate(cols_to_plot):
            row = (i // 2) + 1
            col_pos = (i % 2) + 1
            fig_dist.add_trace(
                go.Histogram(x=df[col], name=col, nbinsx=30),
                row=row, col=col_pos
            )
        
        fig_dist.update_layout(
            title="Distribution of Numeric Features",
            showlegend=False,
            height=600
        )
        plots['distribution'] = fig_dist
    
    if len(numeric_cols) >= 3:
        x_col, y_col, size_col = numeric_cols[0], numeric_cols[1], numeric_cols[2]
        
        # Create 2D bubble chart
        fig_bubble = px.scatter(
            df, 
            x=x_col, 
            y=y_col,
            size=size_col,
            color=target_col if target_col and target_col in df.columns else size_col,
            hover_data=[size_col],
            title=f"2D Bubble Chart: {x_col} vs {y_col} (size: {size_col})",
            height=600,
            size_max=60
        )
        
        fig_bubble.update_layout(
            paper_bgcolor='#1e1e3f',
            plot_bgcolor='#1e1e3f',
            font_color='#ffffff',
            xaxis=dict(gridcolor='#2a2a3e'),
            yaxis=dict(gridcolor='#2a2a3e')
        )
        
        plots['bubble_chart'] = fig_bubble
    
    return plots

def create_sidebar():
    """Create the sidebar without authentication"""
    st.sidebar.markdown('<h2 style="color: #4facfe; margin-bottom: 2rem;">📊 ML Dashboard</h2>', unsafe_allow_html=True)
    
    st.sidebar.markdown('<h4 style="color: #ffffff; margin-bottom: 1rem;">DATASET CONTROLS</h4>', unsafe_allow_html=True)
    dataset_option = st.sidebar.radio(
        "Choose dataset source:",
        ["Upload CSV", "Built-in Dataset"],
        key="dataset_option"
    )
    
    return dataset_option

def create_circular_progress(value, label, color_class):
    """Create circular progress indicator"""
    return f"""
    <div style="text-align: center; margin: 1rem;">
        <div class="progress-circle {color_class}">
            <div style="background-color: #1e1e3f; width: 80px; height: 80px; border-radius: 50%; display: flex; align-items: center; justify-content: center; font-size: 1.5rem; font-weight: bold;">
                {value}
            </div>
        </div>
        <div class="metric-label">{label}</div>
    </div>
    """

def get_dataset_metrics(df=None):
    """Get metrics from dataset"""
    if df is not None:
        null_percentage = (df.isnull().sum().sum() / (df.shape[0] * df.shape[1]) * 100)
        data_quality = max(0, 100 - null_percentage)
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            unique_values = df[numeric_cols].nunique().sum()
            total_possible = len(numeric_cols) * df.shape[0]
            feature_diversity = min(100, (unique_values / total_possible) * 100)
        else:
            feature_diversity = 50
        
        completeness = min(100, (df.notna().sum().sum() / (df.shape[0] * df.shape[1])) * 100)
        
        return [
            (int(data_quality), "Data Quality"),
            (int(feature_diversity), "Feature Diversity"), 
            (int(completeness), "Completeness")
        ]
    return [(61, "Quality"), (52, "Diversity"), (79, "Complete")]

def create_performance_bar_chart(df=None):
    """Create performance bar chart"""
    if df is not None:
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        x_vals = list(range(1, min(9, len(numeric_cols) + 1)))
        if len(numeric_cols) > 0:
            y_vals = [df[col].var() * 1000 if not pd.isna(df[col].var()) else 1000 for col in numeric_cols[:len(x_vals)]]
        else:
            y_vals = [1000] * len(x_vals)
        max_idx = y_vals.index(max(y_vals)) if y_vals else 0
        colors = ['#ffd93d' if i == max_idx else '#2a2a3e' for i in range(len(x_vals))]
    else:
        x_vals = list(range(1, 9))
        y_vals = [15000, 25000, 35000, 45000, 55000, 40000, 30000, 20000]
        colors = ['#2a2a3e'] * 7 + ['#ffd93d']
    
    fig = go.Figure(data=go.Bar(x=x_vals, y=y_vals, marker_color=colors))
    fig.update_layout(
        title="Dataset Performance Metrics" if df is not None else "Performance Metrics",
        paper_bgcolor='#1e1e3f',
        plot_bgcolor='#1e1e3f',
        font_color='#ffffff',
        xaxis=dict(color='#ffffff', gridcolor='#2a2a3e'),
        yaxis=dict(color='#ffffff', gridcolor='#2a2a3e'),
        height=300
    )
    return fig

def create_weekly_analysis_chart(df=None):
    """Create weekly analysis chart"""
    if df is not None:
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) >= 5:
            days = [col[:10] for col in numeric_cols[:5]]
            values = [int(df[col].std() * 100) if not pd.isna(df[col].std()) else 50 for col in numeric_cols[:5]]
        else:
            days = [col[:10] for col in df.columns[:5]]
            values = [50] * min(5, len(df.columns))
    else:
        days = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri']
        values = [45, 62, 38, 71, 55]
    
    colors = ['#4facfe', '#00ff88', '#ffd93d', '#ff6b9d', '#a8e6cf']
    
    fig = go.Figure()
    for i, (day, value, color) in enumerate(zip(days, values, colors[:len(days)])):
        fig.add_trace(go.Bar(x=[day], y=[value], marker_color=color, showlegend=False))
    
    fig.update_layout(
        title="Feature Analysis",
        paper_bgcolor='#1e1e3f',
        plot_bgcolor='#1e1e3f',
        font_color='#ffffff',
        height=200
    )
    return fig

def create_area_chart(df=None):
    """Create area chart"""
    if df is not None and len(df) > 10:
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        x_vals = list(range(1, min(11, len(df) + 1)))
        
        if len(numeric_cols) >= 3:
            y1 = df[numeric_cols[0]][:len(x_vals)].cumsum().tolist()
            y2 = df[numeric_cols[1]][:len(x_vals)].cumsum().tolist()
            y3 = df[numeric_cols[2]][:len(x_vals)].cumsum().tolist()
        else:
            y1 = [i * 10 for i in x_vals]
            y2 = [i * 8 for i in x_vals]
            y3 = [i * 6 for i in x_vals]
    else:
        x_vals = list(range(1, 11))
        y1 = [100, 200, 150, 300, 250, 400, 350, 300, 250, 200]
        y2 = [80, 150, 120, 250, 200, 350, 300, 250, 200, 150]
        y3 = [60, 120, 100, 200, 150, 300, 250, 200, 150, 100]
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x_vals, y=y1, fill='tonexty', name='Series 1', line_color='#4facfe'))
    fig.add_trace(go.Scatter(x=x_vals, y=y2, fill='tonexty', name='Series 2', line_color='#ff6b9d'))
    fig.add_trace(go.Scatter(x=x_vals, y=y3, fill='tozeroy', name='Series 3', line_color='#00ff88'))
    
    fig.update_layout(
        title="Dataset Trends",
        paper_bgcolor='#1e1e3f',
        plot_bgcolor='#1e1e3f',
        font_color='#ffffff',
        showlegend=False,
        height=200
    )
    return fig

def create_population_dynamic_chart(df=None):
    """Create population dynamics chart"""
    regions = ['North America', 'South America', 'Europe', 'Africa', 'Asia', 'Oceania']
    population = [536, 263, 372, 2283, 3555, 876]
    
    if df is not None:
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) >= 6:
            regions = [col[:15] for col in numeric_cols[:6]]
            population = [df[col].sum() for col in numeric_cols[:6]]
    
    fig = go.Figure(data=[
        go.Bar(
            x=regions,
            y=population,
            marker_color=['#ff6b9d', '#4facfe', '#00ff88', '#ffd93d', '#a8e6cf', '#ff9f68'],
            text=population,
            textposition='auto',
        )
    ])
    
    fig.update_layout(
        title="World Population Value",
        paper_bgcolor='#1e1e3f',
        plot_bgcolor='#1e1e3f',
        font_color='#ffffff',
        height=300,
        showlegend=False,
        xaxis=dict(tickangle=-45, gridcolor='#2a2a3e', color='#ffffff'),
        yaxis=dict(gridcolor='#2a2a3e', color='#ffffff'),
        margin=dict(t=40, b=0, l=0, r=0)
    )
    return fig

def get_system_metrics(df=None):
    """Get system metrics"""
    if df is not None:
        return [
            (f"{df.shape[0]:,}", "Total Rows"),
            (f"{df.shape[1]:,}", "Total Columns"),
            (f"{df.select_dtypes(include=[np.number]).shape[1]:,}", "Numeric Features")
        ]
    return [("7,578", "Active Users"), ("25,940", "Total Sessions"), ("11,052", "Data Points")]

def get_performance_trends(df=None):
    """Get performance trends"""
    if df is not None:
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) >= 3:
            correlations = []
            for col in numeric_cols[1:4]:
                corr = df[numeric_cols[0]].corr(df[col])
                if not pd.isna(corr):
                    correlations.append((f"{abs(corr)*1000:.0f}", f"{'+' if corr > 0 else '-'}{abs(corr)*100:.0f}%"))
                else:
                    correlations.append(("500", "+25%"))
        else:
            correlations = [("500", "+25%"), ("300", "-15%"), ("750", "+40%")]
        
        colors = ["#4facfe", "#00ff88", "#ffd93d"]
        return [(corr[0], corr[1], colors[i]) for i, corr in enumerate(correlations)]
    return [("957", "+35%", "#4facfe"), ("225", "-17%", "#00ff88"), ("570", "+48%", "#ffd93d")]

def create_world_map_chart(df=None):
    """Create default chart"""
    fig = go.Figure()
    if df is not None:
        fig.add_annotation(
            text=f"Dataset loaded: {df.shape[0]} rows × {df.shape[1]} cols",
            xref="paper", yref="paper", x=0.5, y=0.5,
            showarrow=False,
            font=dict(size=14, color="#ffffff")
        )
    else:
        fig.add_annotation(
            text="No data available",
            xref="paper", yref="paper", x=0.5, y=0.5,
            showarrow=False,
            font=dict(size=14, color="#ffffff")
        )
    fig.update_layout(
        paper_bgcolor='#1e1e3f',
        plot_bgcolor='#1e1e3f',
        height=300
    )
    return fig

def align_features_for_model(df, model):
    """Align dataset features with model's expected features"""
    try:
        if hasattr(model, 'feature_names_in_'):
            # Get model's expected features
            expected_features = model.feature_names_in_
            
            # Get available features from dataset
            available_features = df.select_dtypes(include=[np.number]).columns.tolist()
            
            # Find common features
            common_features = [f for f in expected_features if f in available_features]
            
            if len(common_features) == 0:
                st.error("❌ No common features found between dataset and model")
                return None
            
            if len(common_features) < len(expected_features):
                missing_features = [f for f in expected_features if f not in common_features]
                st.warning(f"⚠️ Missing features: {missing_features}")
                st.info(f"📊 Using {len(common_features)} out of {len(expected_features)} features")
            
            # Return aligned dataframe
            return df[common_features]
        else:
            # If model doesn't have feature names, return numeric columns
            return df.select_dtypes(include=[np.number])
    except Exception as e:
        st.error(f"❌ Error aligning features: {str(e)}")
        return None

def detect_task_type(y):
    """Detect if target is for classification or regression"""
    try:
        # Check if target is numeric
        if not pd.api.types.is_numeric_dtype(y):
            return "classification"
        
        # Count unique values
        unique_values = y.nunique()
        total_values = len(y)
        
        # If less than 20 unique values and they represent less than 10% of total, likely classification
        if unique_values <= 20 and (unique_values / total_values) < 0.1:
            return "classification"
        
        # If values are integers and within a reasonable range, likely classification
        if y.dtype in ['int64', 'int32'] and unique_values <= 50:
            return "classification"
        
        # Otherwise, likely regression
        return "regression"
    except:
        return "classification"  # Default to classification if detection fails

def preprocess_dataset(df, target_col):
    """Preprocess dataset by handling missing values and data types"""
    if df is None or target_col is None:
        return None, None
    
    try:
        # Separate features and target
        X = df.drop(target_col, axis=1)
        y = df[target_col].copy()
        
        # Detect task type
        task_type = detect_task_type(y)
        st.info(f"🎯 Detected task type: {task_type.upper()}")
        
        # For classification, ensure target is integer
        if task_type == "classification":
            try:
                # Try to convert to integer if possible
                if y.dtype in ['float64', 'float32']:
                    # Check if all values are whole numbers
                    if y.dropna().apply(lambda x: x.is_integer()).all():
                        y = y.astype(int)
                        st.info("📊 Converted target to integer for classification")
                    else:
                        # If not whole numbers, create bins for classification
                        st.warning("⚠️ Target contains non-integer values. Creating bins for classification...")
                        y = pd.cut(y, bins=5, labels=False, duplicates='drop')
                        st.info("📊 Created 5 bins for classification")
            except:
                pass
        
        # Get numeric columns
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) == 0:
            st.error("❌ No numeric features found in dataset")
            return None, None
        
        # Create numeric feature matrix
        X_numeric = X[numeric_cols].copy()
        
        # Check for columns with all NaN values and warn user
        all_nan_cols = X_numeric.columns[X_numeric.isnull().all()].tolist()
        if all_nan_cols:
            st.warning(f"⚠️ Found {len(all_nan_cols)} columns with all NaN values: {all_nan_cols}")
            st.info("These columns will be automatically dropped during preprocessing.")
        
        # Handle missing values in features
        if X_numeric.isnull().any().any():
            total_missing = X_numeric.isnull().sum().sum()
            st.warning(f"⚠️ Found {total_missing} missing values. Attempting to fix...")
            
            # Strategy 1: Drop columns that are entirely NaN
            cols_to_drop = []
            for col in X_numeric.columns:
                if X_numeric[col].isnull().all():
                    cols_to_drop.append(col)
                    st.info(f"🗑️ Dropping column '{col}' (entirely NaN)")
            
            if cols_to_drop:
                X_numeric = X_numeric.drop(columns=cols_to_drop)
                st.success(f"✅ Dropped {len(cols_to_drop)} entirely empty columns")
                
                # Check if we still have numeric columns after dropping
                if len(X_numeric.columns) == 0:
                    st.error("❌ No numeric features remaining after dropping empty columns")
                    return None, None
            
            # Strategy 2: Mean imputation for remaining columns with some missing values
            for col in X_numeric.columns:
                if X_numeric[col].isnull().any():
                    mean_val = X_numeric[col].mean()
                    if not pd.isna(mean_val):  # Only if mean is not NaN
                        X_numeric[col].fillna(mean_val, inplace=True)
                        st.info(f"📊 Filled missing values in '{col}' with mean: {mean_val:.2f}")
                    else:
                        # If mean is NaN, use median
                        median_val = X_numeric[col].median()
                        if not pd.isna(median_val):
                            X_numeric[col].fillna(median_val, inplace=True)
                            st.info(f"📊 Filled missing values in '{col}' with median: {median_val:.2f}")
                        else:
                            # If both mean and median are NaN, use 0
                            X_numeric[col].fillna(0, inplace=True)
                            st.info(f"📊 Filled missing values in '{col}' with 0 (no valid statistics)")
            
            # Strategy 3: Forward fill then backward fill for any remaining NaN
            if X_numeric.isnull().any().any():
                st.warning("⚠️ Using forward/backward fill for remaining missing values")
                X_numeric.fillna(method='ffill', inplace=True)
                X_numeric.fillna(method='bfill', inplace=True)
                
                # Final check
                if X_numeric.isnull().any().any():
                    st.error("❌ Could not handle all missing values")
                    return None, None
        
        # Handle missing values in target
        if y.isnull().any():
            missing_target = y.isnull().sum()
            st.warning(f"⚠️ Found {missing_target} missing values in target variable")
            
            # Remove rows with missing target values
            valid_idx = y[~y.isnull()].index
            X_numeric = X_numeric.loc[valid_idx]
            y = y.loc[valid_idx]
        
        # Final validation
        if len(X_numeric) < 10:
            st.error(f"❌ Dataset too small after preprocessing ({len(X_numeric)} samples)")
            return None, None
        
        st.success("✅ Data preprocessing completed successfully")
        return X_numeric, y, task_type
        
    except Exception as e:
        st.error(f"❌ Error during preprocessing: {str(e)}")
        return None, None, None

def main():
    init_session_state()
    
    # Add welcome message directly
    dataset_option = create_sidebar()
    
    df = st.session_state.current_df
    target_col = st.session_state.target_col
    
    if dataset_option == "Upload CSV":
        uploaded_file = st.sidebar.file_uploader("Choose a CSV file", type="csv")
        
        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
                if validate_dataset(df):
                    st.sidebar.success("✅ Dataset uploaded!")
                    target_col = st.sidebar.selectbox(
                        "Select target column (optional):",
                        ["None"] + list(df.columns)
                    )
                    target_col = None if target_col == "None" else target_col
                    st.session_state.current_df = df
                    st.session_state.target_col = target_col
            except Exception as e:
                st.sidebar.error(f"Error: {str(e)}")
    
    else:
        builtin_option = st.sidebar.selectbox(
            "Select dataset:",
            ["Iris", "Wine", "Breast Cancer"]
        )
        
        if st.sidebar.button("Load Dataset"):
            df, target_names = load_builtin_dataset(builtin_option)
            if validate_dataset(df):
                target_col = 'target'
                st.sidebar.success(f"✅ {builtin_option} loaded!")
                st.session_state.current_df = df
                st.session_state.target_col = target_col
    
    # Main dashboa  rd layout
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown('<div class="content-card">', unsafe_allow_html=True)
        metrics = get_dataset_metrics(df)
        color_classes = ["progress-green", "progress-blue", "progress-pink"]
        for i, (value, label) in enumerate(metrics[:2]):
            st.markdown(create_circular_progress(str(value), label, color_classes[i]), unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="content-card">', unsafe_allow_html=True)
        fig_bar = create_performance_bar_chart(df)
        st.plotly_chart(fig_bar, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # Second row
    col3, col4 = st.columns(2)
    
    with col3:
        st.markdown('<div class="content-card">', unsafe_allow_html=True)
        st.markdown('<h4 style="color: #ffffff;">Feature Analysis</h4>', unsafe_allow_html=True)
        fig_days = create_weekly_analysis_chart(df)
        st.plotly_chart(fig_days, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col4:
        st.markdown('<div class="content-card">', unsafe_allow_html=True)
        st.markdown('<h4 style="color: #ffffff;">Dataset Trends</h4>', unsafe_allow_html=True)
        fig_area = create_area_chart(df)
        st.plotly_chart(fig_area, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # Third row
    st.markdown('<div class="content-card">', unsafe_allow_html=True)
    population_fig = create_population_dynamic_chart(df)
    st.plotly_chart(population_fig, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # Dataset analysis section
    if df is not None:
        with st.expander("📊 Dataset Analysis (Click to expand)", expanded=False):
            st.subheader("Dataset Information")
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Shape", f"{df.shape[0]} rows × {df.shape[1]} columns")
            
            with col2:
                st.metric("Null Values", df.isnull().sum().sum())
            
            with col3:
                st.metric("Numeric Columns", len(df.select_dtypes(include=[np.number]).columns))
            
            with col4:
                st.metric("Categorical Columns", len(df.select_dtypes(include=['object']).columns))
            
            st.dataframe(df.head(10), use_container_width=True)
            
            # Create advanced visualizations
            st.subheader("Advanced Visualizations")
            plots = create_advanced_plots(df, target_col)
            
            if plots:
                for plot_name, fig in plots.items():
                    st.plotly_chart(fig, use_container_width=True)
            
            # ML functionality
            if target_col is not None:
                st.subheader("🤖 Machine Learning")
                
                # Add pre-trained model option
                use_pretrained = st.checkbox("Use pre-trained model from model/", value=False)
                
                if use_pretrained:
                    # Load and evaluate pre-trained models
                    import joblib
                    import pickle
                    import os
                    
                    model_files = {
                        "SVM": "model/svm_model.joblib",
                        "KNN": "model/knn_model.pkl", 
                        "Decision Tree": "model/decision_tree_classifier_model.pkl"
                    }
                    
                    available_models = []
                    for name, path in model_files.items():
                        if os.path.exists(path):
                            available_models.append(name)
                    
                    if available_models:
                        selected_model = st.selectbox("Choose pre-trained model:", available_models)
                        
                        if st.button("Evaluate Pre-trained Model"):
                            try:
                                model_path = model_files[selected_model]
                                if model_path.endswith('.joblib'):
                                    model = joblib.load(model_path)
                                else:
                                    with open(model_path, 'rb') as f:
                                        model = pickle.load(f)
    
                                # Preprocess data
                                X_processed, y_processed, task_type = preprocess_dataset(df, target_col)
    
                                if X_processed is not None and y_processed is not None:
                                    # Align features when model provides feature names
                                    X_aligned = None
                                    if hasattr(model, 'feature_names_in_'):
                                        X_aligned = align_features_for_model(X_processed, model)
                                        if X_aligned is None:
                                            st.error("❌ Could not align dataset columns with model.feature_names_in_.")
                                            raise RuntimeError("feature alignment failed")
                                    else:
                                        # If model doesn't expose names, check expected feature count
                                        if hasattr(model, 'n_features_in_'):
                                            expected = int(model.n_features_in_)
                                            actual = X_processed.shape[1]
                                            if expected != actual:
                                                st.warning(f"⚠️ Model expects {expected} features but dataset has {actual}.")
    
                                                cols = list(X_processed.columns)
                                                default = cols[:expected]
                                                st.info("Select exactly the columns to use as model input (order preserved).")
    
                                                selected_cols = st.multiselect(
                                                    "Select input columns for the pre-trained model:",
                                                    options=cols,
                                                    default=default,
                                                    key="pretrained_input_cols"
                                                )
    
                                                if len(selected_cols) != expected:
                                                    st.error(f"Please select exactly {expected} columns (selected {len(selected_cols)}).")
                                                    raise RuntimeError("incorrect number of columns selected for pre-trained model")
    
                                                # preserve column order chosen by user
                                                X_aligned = X_processed[selected_cols]
                                            else:
                                                X_aligned = X_processed
                                        else:
                                            # fallback: try to use same number of first columns as a last resort
                                            st.warning("⚠️ Model does not expose feature names or feature count. Attempting to use first N numeric columns.")
                                            X_aligned = X_processed.iloc[:, :min(X_processed.shape[1], getattr(model, 'n_features_in_', X_processed.shape[1]))]
    
                                    # Final shape check before prediction
                                    if X_aligned is None or X_aligned.shape[1] == 0:
                                        st.error("❌ No valid input features available for the pre-trained model.")
                                    else:
                                        # Split data for evaluation
                                        test_size = 0.3 if len(X_aligned) < 50 else 0.2
                                        try:
                                            X_train, X_test, y_train, y_test = train_test_split(
                                                X_aligned, y_processed, test_size=test_size, random_state=42, stratify=y_processed)
                                        except ValueError:
                                            X_train, X_test, y_train, y_test = train_test_split(
                                                X_aligned, y_processed, test_size=test_size, random_state=42)
    
                                        # Make predictions
                                        y_pred = model.predict(X_test)
                                        test_accuracy = accuracy_score(y_test, y_pred)
    
                                        st.success(f"✅ Pre-trained {selected_model} Model | Test Accuracy: {test_accuracy:.2%}")
    
                                        # Display results
                                        col1, col2 = st.columns(2)
    
                                        with col1:
                                            st.metric("Test Accuracy", f"{test_accuracy:.2%}")
    
                                        with col2:
                                            st.metric("Test Samples", len(y_test))
    
                                        # Confusion matrix
                                        cm = confusion_matrix(y_test, y_pred)
                                        fig_cm = px.imshow(cm, text_auto=True,
                                                         title="Confusion Matrix",
                                                         color_continuous_scale="Blues",
                                                         labels=dict(x="Predicted", y="Actual"))
                                        fig_cm.update_layout(
                                            paper_bgcolor='#1e1e3f',
                                            plot_bgcolor='#1e1e3f',
                                            font_color='#ffffff'
                                        )
                                        st.plotly_chart(fig_cm, use_container_width=True)
    
                                        # Classification report
                                        st.text("Classification Report:")
                                        report = classification_report(y_test, y_pred)
                                        st.code(report)
    
                                        # mark trained/evaluated
                                        st.session_state.model_trained = True
                            except Exception as e:
                                st.error(f"❌ Error loading/evaluating pre-trained model: {str(e)}")
                    else:
                        st.warning("⚠️ No pre-trained models found in model/ directory")

                else:
                    # Original training logic
                    model_choice = st.selectbox("Choose a model:", 
                        ["Support Vector Machine", "K-Nearest Neighbors", "Decision Tree"])
                    
                    if st.button("Train Model"):
                        with st.spinner("Training model..."):
                            X_processed, y_processed, task_type = preprocess_dataset(df, target_col)
                            
                            if X_processed is not None and y_processed is not None:
                                # Continue with model training using X_processed and y_processed
                                # Adjust test size based on dataset size
                                test_size = 0.3 if len(X_processed) < 50 else 0.2
                                
                                # Handle stratification carefully
                                try:
                                    X_train, X_test, y_train, y_test = train_test_split(
                                        X_processed, y_processed, test_size=test_size, random_state=42, stratify=y_processed)
                                except ValueError:
                                    # If stratify fails (too few samples per class), split without it
                                    X_train, X_test, y_train, y_test = train_test_split(
                                        X_processed, y_processed, test_size=test_size, random_state=42)
                                
                                # Determine n_neighbors based on training set size
                                n_neighbors = min(5, max(1, len(X_train) // 4))
                                
                                # Select models based on task type
                                if task_type == "classification":
                                    models = {
                                        "Support Vector Machine": SVC(kernel='rbf', C=10, gamma='scale', random_state=42),
                                        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=n_neighbors, weights='distance', metric='euclidean'),
                                        "Decision Tree": DecisionTreeClassifier(max_depth=None, min_samples_split=2, random_state=42),
                                        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=None, min_samples_split=2, random_state=42),
                                        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
                                    }
                                else:  # regression
                                    models = {
                                        "Support Vector Machine": SVR(kernel='rbf', C=10, gamma='scale'),
                                        "K-Nearest Neighbors": KNeighborsRegressor(n_neighbors=n_neighbors, weights='distance', metric='euclidean'),
                                        "Decision Tree": DecisionTreeRegressor(max_depth=None, min_samples_split=2, random_state=42),
                                        "Random Forest": RandomForestRegressor(n_estimators=100, max_depth=None, min_samples_split=2, random_state=42),
                                        "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
                                    }
                                
                                results = {}
                                st.write("**Training Progress:**")
                                progress_bar = st.progress(0)
                                
                                for idx, (name, model) in enumerate(models.items()):
                                    model.fit(X_train, y_train)
                                    y_pred = model.predict(X_test)
                                    
                                    if task_type == "classification":
                                        test_acc = accuracy_score(y_test, y_pred)
                                        cv_scores = cross_val_score(model, X_processed, y_processed, cv=min(5, len(X_processed)//2), scoring='accuracy')
                                        cv_acc = cv_scores.mean()
                                        
                                        results[name] = {
                                            'model': model, 
                                            'test_accuracy': test_acc, 
                                            'cv_accuracy': cv_acc,
                                            'predictions': y_pred,
                                            'task_type': 'classification'
                                        }
                                    else:  # regression
                                        test_r2 = r2_score(y_test, y_pred)
                                        test_mse = mean_squared_error(y_test, y_pred)
                                        test_mae = mean_absolute_error(y_test, y_pred)
                                        
                                        cv_scores = cross_val_score(model, X_processed, y_processed, cv=min(5, len(X_processed)//2), scoring='r2')
                                        cv_r2 = cv_scores.mean()
                                        
                                        results[name] = {
                                            'model': model, 
                                            'test_r2': test_r2, 
                                            'test_mse': test_mse,
                                            'test_mae': test_mae,
                                            'cv_r2': cv_r2,
                                            'predictions': y_pred,
                                            'task_type': 'regression'
                                        }
                                    
                                    progress_bar.progress((idx + 1) / len(models))
                                
                                progress_bar.empty()
                                
                                # Find best model based on cross-validation score
                                if task_type == "classification":
                                    best_model_name = max(results, key=lambda x: results[x]['cv_accuracy'])
                                    best_cv_accuracy = results[best_model_name]['cv_accuracy']
                                    best_test_accuracy = results[best_model_name]['test_accuracy']
                                    best_predictions = results[best_model_name]['predictions']
                                    
                                    # Display results
                                    st.success(f"✅ Best Model: {best_model_name} | Test Accuracy: {best_test_accuracy:.2%} | CV Accuracy: {best_cv_accuracy:.2%}")
                                    
                                    if best_test_accuracy == 1.0:
                                        st.warning("⚠️ 100% test accuracy detected! This may indicate overfitting. Check CV accuracy for true performance.")
                                    
                                    # Show all model accuracies
                                    st.subheader("All Model Performance")
                                    acc_df = pd.DataFrame([
                                        {
                                            "Model": name, 
                                            "Test Accuracy": f"{data['test_accuracy']:.2%}",
                                            "CV Accuracy": f"{data['cv_accuracy']:.2%}"
                                        } 
                                        for name, data in results.items()
                                    ])
                                    st.dataframe(acc_df, use_container_width=True)
                                else:  # regression
                                    best_model_name = max(results, key=lambda x: results[x]['cv_r2'])
                                    best_cv_r2 = results[best_model_name]['cv_r2']
                                    best_test_r2 = results[best_model_name]['test_r2']
                                    best_test_mse = results[best_model_name]['test_mse']
                                    best_test_mae = results[best_model_name]['test_mae']
                                    best_predictions = results[best_model_name]['predictions']
                                    
                                    # Display results
                                    st.success(f"✅ Best Model: {best_model_name} | Test R²: {best_test_r2:.3f} | CV R²: {best_cv_r2:.3f}")
                                    
                                    # Show all model performance
                                    st.subheader("All Model Performance")
                                    acc_df = pd.DataFrame([
                                        {
                                            "Model": name, 
                                            "Test R²": f"{data['test_r2']:.3f}",
                                            "Test MSE": f"{data['test_mse']:.3f}",
                                            "Test MAE": f"{data['test_mae']:.3f}",
                                            "CV R²": f"{data['cv_r2']:.3f}"
                                        } 
                                        for name, data in results.items()
                                    ])
                                    st.dataframe(acc_df, use_container_width=True)
                                
                                # Use best model for evaluation
                                y_pred = best_predictions
                                
                                # Show confusion matrix and classification report only for classification
                                if task_type == "classification":
                                    # Confusion matrix
                                    cm = confusion_matrix(y_test, y_pred)
                                    fig_cm = px.imshow(cm, text_auto=True, 
                                                     title="Confusion Matrix",
                                                     color_continuous_scale="Blues",
                                                     labels=dict(x="Predicted", y="Actual"))
                                    fig_cm.update_layout(
                                        paper_bgcolor='#1e1e3f',
                                        plot_bgcolor='#1e1e3f',
                                        font_color='#ffffff'
                                    )
                                    st.plotly_chart(fig_cm, use_container_width=True)
                                    
                                    # Classification report
                                    st.text("Classification Report:")
                                    report = classification_report(y_test, y_pred)
                                    st.code(report)
                                else:  # regression
                                    # Show regression metrics
                                    st.subheader("Regression Metrics")
                                    col1, col2, col3 = st.columns(3)
                                    with col1:
                                        st.metric("R² Score", f"{best_test_r2:.3f}")
                                    with col2:
                                        st.metric("Mean Squared Error", f"{best_test_mse:.3f}")
                                    with col3:
                                        st.metric("Mean Absolute Error", f"{best_test_mae:.3f}")
                                
                                # Prediction-based visualizations
                                st.subheader("📈 Prediction Visualizations")
                                
                                # Create a dataframe with predictions
                                pred_df = X_processed.copy()
                                pred_df['Actual'] = y_processed
                                
                                # Get predictions for entire dataset
                                try:
                                    # Get predictions using the best model
                                    pred_df['Predicted'] = results[best_model_name]['model'].predict(X_processed)
                                    
                                    if task_type == "classification":
                                        pred_df['Correct'] = pred_df['Actual'] == pred_df['Predicted']
                                        
                                        # 1. Prediction Accuracy Distribution
                                        col1, col2 = st.columns(2)
                                        
                                        with col1:
                                            correct_counts = pred_df['Correct'].value_counts()
                                            fig_acc_dist = px.pie(
                                                values=correct_counts.values,
                                                names=['Correct' if x else 'Incorrect' for x in correct_counts.index],
                                                title="Prediction Accuracy Distribution",
                                                color_discrete_sequence=['#00ff88', '#ff6b9d']
                                            )
                                            fig_acc_dist.update_layout(
                                                paper_bgcolor='#1e1e3f',
                                                plot_bgcolor='#1e1e3f',
                                                font_color='#ffffff'
                                            )
                                            st.plotly_chart(fig_acc_dist, use_container_width=True)
                                        
                                        with col2:
                                            # Prediction counts by class
                                            pred_counts = pd.DataFrame({
                                                'Actual': pred_df['Actual'].value_counts(),
                                                'Predicted': pred_df['Predicted'].value_counts()
                                            }).fillna(0)
                                            
                                            fig_class_comp = go.Figure(data=[
                                                go.Bar(name='Actual', x=pred_counts.index, y=pred_counts['Actual'], marker_color='#4facfe'),
                                                go.Bar(name='Predicted', x=pred_counts.index, y=pred_counts['Predicted'], marker_color='#ffd93d')
                                            ])
                                            fig_class_comp.update_layout(
                                                title="Actual vs Predicted Class Distribution",
                                                barmode='group',
                                                paper_bgcolor='#1e1e3f',
                                                plot_bgcolor='#1e1e3f',
                                                font_color='#ffffff',
                                                xaxis=dict(gridcolor='#2a2a3e'),
                                                yaxis=dict(gridcolor='#2a2a3e')
                                            )
                                            st.plotly_chart(fig_class_comp, use_container_width=True)
                                    else:  # regression
                                        # Calculate residuals
                                        pred_df['Residuals'] = pred_df['Actual'] - pred_df['Predicted']
                                        pred_df['Absolute_Error'] = abs(pred_df['Residuals'])
                                        
                                        # 1. Actual vs Predicted scatter plot
                                        col1, col2 = st.columns(2)
                                        
                                        with col1:
                                            fig_actual_pred = px.scatter(
                                                pred_df,
                                                x='Actual',
                                                y='Predicted',
                                                title="Actual vs Predicted Values",
                                                opacity=0.7
                                            )
                                            # Add perfect prediction line
                                            min_val = min(pred_df['Actual'].min(), pred_df['Predicted'].min())
                                            max_val = max(pred_df['Actual'].max(), pred_df['Predicted'].max())
                                            fig_actual_pred.add_trace(go.Scatter(
                                                x=[min_val, max_val],
                                                y=[min_val, max_val],
                                                mode='lines',
                                                name='Perfect Prediction',
                                                line=dict(dash='dash', color='red')
                                            ))
                                            fig_actual_pred.update_layout(
                                                paper_bgcolor='#1e1e3f',
                                                plot_bgcolor='#1e1e3f',
                                                font_color='#ffffff',
                                                xaxis=dict(gridcolor='#2a2a3e'),
                                                yaxis=dict(gridcolor='#2a2a3e')
                                            )
                                            st.plotly_chart(fig_actual_pred, use_container_width=True)
                                        
                                        with col2:
                                            # Residuals plot
                                            fig_residuals = px.scatter(
                                                pred_df,
                                                x='Predicted',
                                                y='Residuals',
                                                title="Residuals Plot",
                                                opacity=0.7
                                            )
                                            # Add zero line
                                            fig_residuals.add_hline(y=0, line_dash="dash", line_color="red")
                                            fig_residuals.update_layout(
                                                paper_bgcolor='#1e1e3f',
                                                plot_bgcolor='#1e1e3f',
                                                font_color='#ffffff',
                                                xaxis=dict(gridcolor='#2a2a3e'),
                                                yaxis=dict(gridcolor='#2a2a3e')
                                            )
                                            st.plotly_chart(fig_residuals, use_container_width=True)
                                    
                                    # 2. Feature Space with Predictions (2D scatter)
                                    numeric_cols = X_processed.select_dtypes(include=[np.number]).columns
                                    if len(numeric_cols) >= 2:
                                        col1, col2 = st.columns(2)
                                        
                                        with col1:
                                            if task_type == "classification":
                                                # Actual labels
                                                fig_actual = px.scatter(
                                                    pred_df,
                                                    x=numeric_cols[0],
                                                    y=numeric_cols[1],
                                                    color='Actual',
                                                    title=f"Actual Labels: {numeric_cols[0]} vs {numeric_cols[1]}",
                                                    color_continuous_scale='Viridis',
                                                    opacity=0.7
                                                )
                                            else:  # regression
                                                # Actual values
                                                fig_actual = px.scatter(
                                                    pred_df,
                                                    x=numeric_cols[0],
                                                    y=numeric_cols[1],
                                                    color='Actual',
                                                    title=f"Actual Values: {numeric_cols[0]} vs {numeric_cols[1]}",
                                                    color_continuous_scale='Viridis',
                                                    opacity=0.7
                                                )
                                            fig_actual.update_layout(
                                                paper_bgcolor='#1e1e3f',
                                                plot_bgcolor='#1e1e3f',
                                                font_color='#ffffff',
                                                xaxis=dict(gridcolor='#2a2a3e'),
                                                yaxis=dict(gridcolor='#2a2a3e')
                                            )
                                            st.plotly_chart(fig_actual, use_container_width=True)
                                        
                                        with col2:
                                            if task_type == "classification":
                                                # Predicted labels with error highlighting
                                                fig_pred = px.scatter(
                                                    pred_df,
                                                    x=numeric_cols[0],
                                                    y=numeric_cols[1],
                                                    color='Predicted',
                                                    symbol='Correct',
                                                    title=f"Predictions: {numeric_cols[0]} vs {numeric_cols[1]}",
                                                    color_continuous_scale='Viridis',
                                                    opacity=0.7
                                                )
                                            else:  # regression
                                                # Predicted values with error highlighting
                                                fig_pred = px.scatter(
                                                    pred_df,
                                                    x=numeric_cols[0],
                                                    y=numeric_cols[1],
                                                    color='Predicted',
                                                    size='Absolute_Error',
                                                    title=f"Predictions: {numeric_cols[0]} vs {numeric_cols[1]} (size=error)",
                                                    color_continuous_scale='Viridis',
                                                    opacity=0.7
                                                )
                                            fig_pred.update_layout(
                                                paper_bgcolor='#1e1e3f',
                                                plot_bgcolor='#1e1e3f',
                                                font_color='#ffffff',
                                                xaxis=dict(gridcolor='#2a2a3e'),
                                                yaxis=dict(gridcolor='#2a2a3e')
                                            )
                                            st.plotly_chart(fig_pred, use_container_width=True)
                                    
                                    # 3. Prediction confidence (only for classification)
                                    if task_type == "classification" and hasattr(results[best_model_name]['model'], 'predict_proba'):
                                        try:
                                            proba = results[best_model_name]['model'].predict_proba(X_processed)
                                            pred_df['Confidence'] = proba.max(axis=1)
                                            
                                            fig_conf = px.histogram(
                                                pred_df,
                                                x='Confidence',
                                                color='Correct',
                                                title="Prediction Confidence Distribution",
                                                nbins=30,
                                                color_discrete_map={True: '#00ff88', False: '#ff6b9d'}
                                            )
                                            fig_conf.update_layout(
                                                paper_bgcolor='#1e1e3f',
                                                plot_bgcolor='#1e1e3f',
                                                font_color='#ffffff',
                                                xaxis=dict(gridcolor='#2a2a3e'),
                                                yaxis=dict(gridcolor='#2a2a3e')
                                            )
                                            st.plotly_chart(fig_conf, use_container_width=True)
                                            
                                            # Show low confidence predictions
                                            low_conf = pred_df[pred_df['Confidence'] < 0.7].sort_values('Confidence')
                                            if len(low_conf) > 0:
                                                st.warning(f"⚠️ {len(low_conf)} predictions with confidence < 70%")
                                                st.dataframe(low_conf.head(10), use_container_width=True)
                                        except:
                                            pass
                                    elif task_type == "regression":
                                        # Show error distribution for regression
                                        fig_error_dist = px.histogram(
                                            pred_df,
                                            x='Absolute_Error',
                                            title="Prediction Error Distribution",
                                            nbins=30
                                        )
                                        fig_error_dist.update_layout(
                                            paper_bgcolor='#1e1e3f',
                                            plot_bgcolor='#1e1e3f',
                                            font_color='#ffffff',
                                            xaxis=dict(gridcolor='#2a2a3e'),
                                            yaxis=dict(gridcolor='#2a2a3e')
                                        )
                                        st.plotly_chart(fig_error_dist, use_container_width=True)
                                        
                                        # Show high error predictions
                                        high_error = pred_df.nlargest(10, 'Absolute_Error')
                                        if len(high_error) > 0:
                                            st.warning(f"⚠️ Top 10 predictions with highest errors")
                                            st.dataframe(high_error[['Actual', 'Predicted', 'Absolute_Error']].head(10), use_container_width=True)
                                    
                                except Exception as pred_error:
                                    st.error(f"Prediction visualization error: {str(pred_error)}")
    else:
        st.info("Upload a CSV file or select a built-in dataset to start.")

if __name__ == "__main__":
    main()

