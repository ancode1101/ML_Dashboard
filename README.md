# 📊 Advanced ML Dashboard

A comprehensive Streamlit dashboard for dataset analysis, advanced visualization, and machine learning model training.

## 🚀 Features

### 📁 Dataset Management
- **CSV Upload**: Upload your own datasets in CSV format
- **Built-in Datasets**: Access to popular datasets (Iris, Wine, Breast Cancer)
- **Dataset Information**: Display shape, column names, null values, and data types

### 📈 Advanced Visualizations
- **Correlation Heatmaps**: Identify relationships between features
- **Distribution Plots**: Understand data distribution patterns
- **Box Plots**: Detect outliers in your data
- **Violin Plots**: Compare distribution shapes across features
- **Scatter Plots**: 2D relationships with trend lines
- **3D Scatter Plots**: Multi-dimensional data exploration
- **Missing Data Heatmaps**: Visualize data quality patterns
- **Pair Plots**: Explore feature relationships (when target column is available)
- **Feature Importance**: Visualize feature correlations with target variable
- **Radar Charts**: Multi-dimensional class comparison
- **Parallel Coordinates**: High-dimensional data visualization
- **Time Series Plots**: Temporal data analysis
- **Sunburst Charts**: Hierarchical data visualization
- **Density Contour Plots**: Data density visualization
- **Categorical Heatmaps**: Cross-tabulation analysis

### 🤖 Machine Learning
- **Model Selection**: Choose from SVM, K-Nearest Neighbors, or Decision Tree
- **Train/Test Split**: Configurable split ratio (default 80/20)
- **Model Evaluation**: Comprehensive metrics including:
  - Accuracy score
  - Classification report
  - Confusion matrix
- **Real-time Training**: Train models with a single click

## 🛠️ Installation

1. **Clone or download** this repository
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## 🎯 Usage

1. **Run the dashboard**:
   ```bash
   streamlit run dashboard.py
   ```

2. **Access the dashboard** in your browser at `http://localhost:8501`

3. **Upload or select a dataset**:
   - Use the sidebar to upload a CSV file, or
   - Choose from built-in datasets (Iris, Wine, Breast Cancer)

4. **Explore your data**:
   - View dataset information and statistics
   - Analyze advanced visualizations
   - Select a target column for classification

5. **Train ML models**:
   - Choose your preferred algorithm
   - Adjust test/train split ratio
   - Click "Train Model" to see results

## 📊 Supported File Formats

- **CSV files** (.csv)
- **Excel files** (.xlsx, .xls) - automatically detected

## 🎨 Dashboard Sections

### Dataset Information
- **Shape**: Number of rows and columns
- **Null Values**: Count of missing values
- **Column Types**: Numeric vs categorical columns
- **Preview**: First 10 rows of your dataset

### Advanced Visualizations
- **Correlation Heatmap**: Feature relationships
- **Distribution Plots**: Data distribution analysis
- **Box Plots**: Outlier detection
- **Violin Plots**: Distribution shape comparison
- **Scatter Plots**: 2D relationships with trend lines
- **3D Scatter Plots**: Multi-dimensional exploration
- **Missing Data Heatmap**: Data quality visualization
- **Pair Plots**: Feature interaction analysis
- **Feature Importance**: Target correlation analysis
- **Radar Charts**: Multi-dimensional class comparison
- **Parallel Coordinates**: High-dimensional visualization
- **Time Series Plots**: Temporal data analysis
- **Sunburst Charts**: Hierarchical data exploration
- **Density Contour Plots**: Data density patterns
- **Categorical Heatmaps**: Cross-tabulation analysis

### Machine Learning
- **Model Selection**: SVM, KNN, Decision Tree
- **Performance Metrics**: Accuracy, precision, recall, F1-score
- **Confusion Matrix**: Visual model performance
- **Classification Report**: Detailed performance breakdown

## 🔧 Technical Details

### Dependencies
- **Streamlit**: Web application framework
- **Pandas**: Data manipulation and analysis
- **NumPy**: Numerical computing
- **Matplotlib/Seaborn**: Static plotting
- **Plotly**: Interactive visualizations
- **Scikit-learn**: Machine learning algorithms

### Model Algorithms
1. **Support Vector Machine (SVM)**: RBF kernel, suitable for complex decision boundaries
2. **K-Nearest Neighbors (KNN)**: k=3, instance-based learning
3. **Decision Tree**: Tree-based classification with random state for reproducibility

## 📈 Example Workflows

### 1. Exploratory Data Analysis
1. Upload your dataset
2. Review dataset information
3. Explore correlation heatmap
4. Check distribution plots for data quality
5. Identify outliers using box plots

### 2. Machine Learning Pipeline
1. Select target column for classification
2. Choose appropriate model algorithm
3. Train model with default parameters
4. Analyze performance metrics
5. Review confusion matrix for detailed insights

### 3. Feature Analysis
1. Use pair plots to understand feature relationships
2. Check feature importance for target prediction
3. Identify most relevant features for your model

## 🎯 Best Practices

- **Data Quality**: Check for null values and outliers before training
- **Feature Selection**: Use correlation analysis to identify redundant features
- **Model Comparison**: Try different algorithms to find the best performer
- **Validation**: Use appropriate train/test splits for reliable evaluation

## 🚨 Troubleshooting

### Common Issues
1. **File Upload Errors**: Ensure CSV files are properly formatted
2. **Memory Issues**: Large datasets may require more RAM
3. **Model Training Errors**: Check that target column is selected and data is numeric

### Performance Tips
- Use smaller datasets for initial exploration
- Consider feature selection for large datasets
- Monitor memory usage with very large files

## 📝 License

This project is open source and available under the MIT License.

## 🤝 Contributing

Feel free to submit issues, feature requests, or pull requests to improve this dashboard.

---

**Happy Analyzing! 🎉**
