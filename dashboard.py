import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.datasets import load_iris, load_wine, load_breast_cancer
import io
import warnings
warnings.filterwarnings('ignore')

# Set page config
st.set_page_config(
    page_title="Advanced ML Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .stSelectbox > div > div {
        background-color: white;
    }
</style>
""", unsafe_allow_html=True)

def load_builtin_dataset(dataset_name):
    """Load built-in datasets"""
    if dataset_name == "Iris":
        data = load_iris()
    elif dataset_name == "Wine":
        data = load_wine()
    elif dataset_name == "Breast Cancer":
        data = load_breast_cancer()
    
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df['target'] = data.target
    return df, data.target_names

def get_model(model_name):
    """Get model instance"""
    if model_name == "Support Vector Machine (SVM)":
        return SVC(kernel='rbf', random_state=42)
    elif model_name == "K-Nearest Neighbors (KNN)":
        return KNeighborsClassifier(n_neighbors=3)
    elif model_name == "Decision Tree":
        return DecisionTreeClassifier(random_state=42)

def create_advanced_plots(df, target_col=None):
    """Create advanced visualizations"""
    plots = {}
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    
    # 1. Correlation Heatmap
    if len(numeric_cols) > 1:
        fig_corr = px.imshow(
            df[numeric_cols].corr(),
            title="Correlation Heatmap",
            color_continuous_scale="RdBu_r",
            aspect="auto"
        )
        plots['correlation'] = fig_corr
    
    # 2. Distribution plots
    if len(numeric_cols) > 0:
        # Select first few numeric columns for distribution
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
    
    # 3. Box plots for outlier detection
    if len(numeric_cols) > 0:
        cols_to_box = numeric_cols[:6] if len(numeric_cols) > 6 else numeric_cols
        fig_box = px.box(
            df[cols_to_box],
            title="Box Plots for Outlier Detection",
            height=500
        )
        fig_box.update_layout(xaxis_tickangle=-45)
        plots['boxplot'] = fig_box
    
    # 4. Violin plots for distribution comparison
    if len(numeric_cols) > 0 and target_col and target_col in df.columns:
        cols_to_violin = numeric_cols[:4] if len(numeric_cols) > 4 else numeric_cols
        fig_violin = go.Figure()
        
        for col in cols_to_violin:
            fig_violin.add_trace(go.Violin(
                y=df[col],
                name=col,
                box_visible=True,
                meanline_visible=True
            ))
        
        fig_violin.update_layout(
            title="Violin Plots - Distribution Comparison",
            yaxis_title="Value",
            height=500
        )
        plots['violin'] = fig_violin
    
    # 5. Scatter plots with trend lines
    if len(numeric_cols) >= 2:
        x_col, y_col = numeric_cols[0], numeric_cols[1]
        try:
            # Try with trendline first
            fig_scatter = px.scatter(
                df, x=x_col, y=y_col,
                title=f"Scatter Plot: {x_col} vs {y_col}",
                trendline="ols",
                height=500
            )
            if target_col and target_col in df.columns:
                fig_scatter = px.scatter(
                    df, x=x_col, y=y_col, color=target_col,
                    title=f"Scatter Plot: {x_col} vs {y_col} (colored by {target_col})",
                    trendline="ols",
                    height=500
                )
        except ImportError:
            # Fallback without trendline if statsmodels not available
            fig_scatter = px.scatter(
                df, x=x_col, y=y_col,
                title=f"Scatter Plot: {x_col} vs {y_col}",
                height=500
            )
            if target_col and target_col in df.columns:
                fig_scatter = px.scatter(
                    df, x=x_col, y=y_col, color=target_col,
                    title=f"Scatter Plot: {x_col} vs {y_col} (colored by {target_col})",
                    height=500
                )
        plots['scatter'] = fig_scatter
    
    # 6. 3D Scatter plot
    if len(numeric_cols) >= 3:
        x_col, y_col, z_col = numeric_cols[0], numeric_cols[1], numeric_cols[2]
        fig_3d = px.scatter_3d(
            df, x=x_col, y=y_col, z=z_col,
            title=f"3D Scatter Plot: {x_col}, {y_col}, {z_col}",
            height=600
        )
        if target_col and target_col in df.columns:
            fig_3d = px.scatter_3d(
                df, x=x_col, y=y_col, z=z_col, color=target_col,
                title=f"3D Scatter Plot: {x_col}, {y_col}, {z_col} (colored by {target_col})",
                height=600
            )
        plots['3d_scatter'] = fig_3d
    
    # 7. Missing data heatmap
    if df.isnull().sum().sum() > 0:
        missing_data = df.isnull()
        fig_missing = px.imshow(
            missing_data.T,
            title="Missing Data Pattern",
            color_continuous_scale="Reds",
            aspect="auto"
        )
        plots['missing_data'] = fig_missing
    
    # 8. Pair plot (if target column exists)
    if target_col and target_col in df.columns and len(numeric_cols) > 1:
        # Select a subset of features for pair plot
        features = numeric_cols[:4] if len(numeric_cols) > 4 else numeric_cols
        fig_pair = px.scatter_matrix(
            df[list(features) + [target_col]],
            dimensions=features,
            color=target_col,
            title="Pair Plot of Features",
            height=600
        )
        plots['pairplot'] = fig_pair
    
    # 9. Feature importance (if target exists)
    if target_col and target_col in df.columns:
        # Calculate feature importance using correlation with target
        numeric_features = [col for col in numeric_cols if col != target_col]
        
        if len(numeric_features) > 0:
            correlations = []
            for feature in numeric_features:
                corr = abs(df[feature].corr(df[target_col]))
                correlations.append(corr)
            
            fig_importance = px.bar(
                x=numeric_features,
                y=correlations,
                title="Feature Importance (Correlation with Target)",
                labels={'x': 'Features', 'y': 'Absolute Correlation'}
            )
            fig_importance.update_layout(xaxis_tickangle=-45)
            plots['importance'] = fig_importance
    
    # 10. Radar chart for multi-dimensional comparison
    if target_col and target_col in df.columns and len(numeric_cols) > 2:
        # Calculate mean values for each target class
        target_values = df[target_col].unique()
        if len(target_values) <= 5:  # Limit to 5 classes for readability
            numeric_features = [col for col in numeric_cols if col != target_col][:6]  # Limit to 6 features
            
            fig_radar = go.Figure()
            
            for target_val in target_values:
                subset = df[df[target_col] == target_val]
                values = [subset[col].mean() for col in numeric_features]
                
                fig_radar.add_trace(go.Scatterpolar(
                    r=values,
                    theta=numeric_features,
                    fill='toself',
                    name=f'Class {target_val}',
                    line=dict(width=2)
                ))
            
            fig_radar.update_layout(
                polar=dict(
                    radialaxis=dict(
                        visible=True,
                        range=[0, max([max([df[col].mean() for col in numeric_features]) for _ in range(1)])]
                    )),
                title="Radar Chart - Feature Comparison by Class",
                height=600
            )
            plots['radar'] = fig_radar
    
    # 11. Parallel coordinates plot
    if target_col and target_col in df.columns and len(numeric_cols) > 2:
        numeric_features = [col for col in numeric_cols if col != target_col][:6]  # Limit to 6 features
        
        fig_parallel = px.parallel_coordinates(
            df[list(numeric_features) + [target_col]],
            dimensions=list(numeric_features) + [target_col],
            color=target_col,
            title="Parallel Coordinates Plot",
            height=500
        )
        plots['parallel'] = fig_parallel
    
    # 12. Time series plot (if datetime column exists)
    datetime_cols = df.select_dtypes(include=['datetime64']).columns
    if len(datetime_cols) > 0 and len(numeric_cols) > 0:
        date_col = datetime_cols[0]
        numeric_col = numeric_cols[0]
        
        fig_time = px.line(
            df.sort_values(date_col),
            x=date_col,
            y=numeric_col,
            title=f"Time Series: {numeric_col} over {date_col}",
            height=500
        )
        plots['time_series'] = fig_time
    
    # 13. Sunburst chart for hierarchical data
    categorical_cols = df.select_dtypes(include=['object']).columns
    if len(categorical_cols) >= 2:
        col1, col2 = categorical_cols[0], categorical_cols[1]
        
        # Create hierarchical data
        hierarchy_data = df.groupby([col1, col2]).size().reset_index(name='count')
        
        fig_sunburst = px.sunburst(
            hierarchy_data,
            path=[col1, col2],
            values='count',
            title=f"Sunburst Chart: {col1} → {col2}",
            height=600
        )
        plots['sunburst'] = fig_sunburst
    
    # 14. Density contour plot
    if len(numeric_cols) >= 2:
        x_col, y_col = numeric_cols[0], numeric_cols[1]
        fig_density = px.density_contour(
            df, x=x_col, y=y_col,
            title=f"Density Contour Plot: {x_col} vs {y_col}",
            height=500
        )
        if target_col and target_col in df.columns:
            fig_density = px.density_contour(
                df, x=x_col, y=y_col, color=target_col,
                title=f"Density Contour Plot: {x_col} vs {y_col} (colored by {target_col})",
                height=500
            )
        plots['density'] = fig_density
    
    # 15. Heatmap for categorical data
    if len(categorical_cols) >= 2:
        col1, col2 = categorical_cols[0], categorical_cols[1]
        
        # Create cross-tabulation
        crosstab = pd.crosstab(df[col1], df[col2])
        
        fig_cat_heatmap = px.imshow(
            crosstab,
            title=f"Categorical Heatmap: {col1} vs {col2}",
            color_continuous_scale="Blues",
            aspect="auto"
        )
        plots['categorical_heatmap'] = fig_cat_heatmap
    
    return plots

def main():
    # Header
    st.markdown('<h1 class="main-header">📊 Advanced ML Dashboard</h1>', unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.title("🎛️ Dashboard Controls")
    
    # Dataset selection
    st.sidebar.subheader("📁 Dataset Selection")
    dataset_option = st.sidebar.radio(
        "Choose dataset source:",
        ["Upload CSV", "Built-in Dataset"]
    )
    
    df = None
    target_col = None
    target_names = None
    
    if dataset_option == "Upload CSV":
        uploaded_file = st.sidebar.file_uploader(
            "Choose a CSV file",
            type="csv",
            help="Upload your dataset in CSV format"
        )
        
        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
                st.sidebar.success("✅ Dataset uploaded successfully!")
                
                # Let user select target column
                if len(df.columns) > 1:
                    target_col = st.sidebar.selectbox(
                        "Select target column (for classification):",
                        ["None"] + list(df.columns)
                    )
                    if target_col == "None":
                        target_col = None
            except Exception as e:
                st.sidebar.error(f"Error reading file: {str(e)}")
    
    else:  # Built-in dataset
        builtin_option = st.sidebar.selectbox(
            "Select built-in dataset:",
            ["Iris", "Wine", "Breast Cancer"]
        )
        
        if st.sidebar.button("Load Dataset"):
            try:
                df, target_names = load_builtin_dataset(builtin_option)
                target_col = 'target'
                st.sidebar.success(f"✅ {builtin_option} dataset loaded!")
            except Exception as e:
                st.sidebar.error(f"Error loading dataset: {str(e)}")
    
    # Main content area
    if df is not None:
        # Dataset info section
        st.subheader("📋 Dataset Information")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Shape", f"{df.shape[0]} rows × {df.shape[1]} columns")
        
        with col2:
            null_count = df.isnull().sum().sum()
            st.metric("Null Values", null_count)
        
        with col3:
            numeric_cols = len(df.select_dtypes(include=[np.number]).columns)
            st.metric("Numeric Columns", numeric_cols)
        
        with col4:
            categorical_cols = len(df.select_dtypes(include=['object']).columns)
            st.metric("Categorical Columns", categorical_cols)
        
        # Display dataset preview
        st.subheader("🔍 Dataset Preview")
        st.dataframe(df.head(10), use_container_width=True)
        
        # Column information
        with st.expander("📊 Column Information"):
            col_info = pd.DataFrame({
                'Column': df.columns,
                'Data Type': df.dtypes,
                'Null Count': df.isnull().sum(),
                'Unique Values': df.nunique()
            })
            st.dataframe(col_info, use_container_width=True)
        
        # Advanced visualizations
        st.subheader("📈 Advanced Visualizations")
        
        if target_col and target_col in df.columns:
            # Update target column with names if available
            if target_names is not None:
                df[target_col] = df[target_col].map({i: name for i, name in enumerate(target_names)})
        
        plots = create_advanced_plots(df, target_col)
        
        # Display plots in tabs
        if plots:
            tab_names = list(plots.keys())
            tabs = st.tabs([name.title() for name in tab_names])
            
            for i, (plot_name, plot_fig) in enumerate(plots.items()):
                with tabs[i]:
                    st.plotly_chart(plot_fig, use_container_width=True)
        
        # Model training section
        st.subheader("🤖 Machine Learning Model Training")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            model_name = st.selectbox(
                "Select Model:",
                ["Support Vector Machine (SVM)", "K-Nearest Neighbors (KNN)", "Decision Tree"]
            )
        
        with col2:
            test_size = st.slider("Test Size", 0.1, 0.4, 0.2, 0.05)
        
        if st.button("🚀 Train Model", type="primary"):
            if target_col is None:
                st.error("❌ Please select a target column for classification!")
            else:
                try:
                    # Prepare data
                    X = df.drop(columns=[target_col])
                    y = df[target_col]
                    
                    # Handle categorical variables
                    X = pd.get_dummies(X)
                    
                    # Split data
                    X_train, X_test, y_train, y_test = train_test_split(
                        X, y, test_size=test_size, random_state=42, stratify=y
                    )
                    
                    # Train model
                    model = get_model(model_name)
                    model.fit(X_train, y_train)
                    
                    # Make predictions
                    y_pred = model.predict(X_test)
                    
                    # Calculate metrics
                    accuracy = accuracy_score(y_test, y_pred)
                    
                    # Display results
                    st.success(f"✅ Model trained successfully!")
                    
                    # Metrics
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric("Accuracy", f"{accuracy:.3f}")
                    
                    with col2:
                        st.metric("Test Samples", len(y_test))
                    
                    with col3:
                        st.metric("Train Samples", len(y_train))
                    
                    # Classification report
                    st.subheader("📊 Classification Report")
                    report = classification_report(y_test, y_pred, output_dict=True)
                    
                    # Convert to DataFrame for better display
                    report_df = pd.DataFrame(report).transpose()
                    st.dataframe(report_df, use_container_width=True)
                    
                    # Confusion Matrix
                    st.subheader("🔢 Confusion Matrix")
                    cm = confusion_matrix(y_test, y_pred)
                    
                    fig_cm = px.imshow(
                        cm,
                        text_auto=True,
                        title="Confusion Matrix",
                        color_continuous_scale="Blues"
                    )
                    st.plotly_chart(fig_cm, use_container_width=True)
                    
                except Exception as e:
                    st.error(f"❌ Error training model: {str(e)}")
    
    else:
        # Welcome message
        st.info("👈 Please select or upload a dataset from the sidebar to get started!")
        
        # Show example of what the dashboard can do
        st.subheader("🎯 Dashboard Features")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("""
            **📊 Data Analysis**
            - Dataset shape and info
            - Null value detection
            - Column statistics
            - Data type analysis
            """)
        
        with col2:
            st.markdown("""
            **📈 Advanced Visualizations**
            - Correlation heatmaps
            - Distribution plots
            - Box plots for outliers
            - Pair plots
            - Feature importance
            """)
        
        with col3:
            st.markdown("""
            **🤖 Machine Learning**
            - SVM, KNN, Decision Tree
            - Train/test split
            - Accuracy metrics
            - Classification reports
            - Confusion matrices
            """)

if __name__ == "__main__":
    main()

