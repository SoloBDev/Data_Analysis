# data_analysis_project.py
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
import numpy as np

# Set style for better looking plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def load_and_explore_dataset():
    """
    Task 1: Load and Explore the Dataset
    """
    print("=" * 50)
    print("TASK 1: LOADING AND EXPLORING THE DATASET")
    print("=" * 50)
    
    try:
        # Load the Iris dataset
        iris = load_iris()
        df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
        df['species'] = iris.target
        df['species'] = df['species'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})
        
        print("Dataset loaded successfully!")
        print(f"Dataset shape: {df.shape}")
        
        # Display first few rows
        print("\nFirst 5 rows of the dataset:")
        print(df.head())
        
        # Explore structure
        print("\nDataset information:")
        print(df.info())
        
        # Check for missing values
        print("\nMissing values in each column:")
        missing_values = df.isnull().sum()
        print(missing_values)
        
        # Clean the dataset (though Iris dataset typically has no missing values)
        if missing_values.sum() > 0:
            print("\nCleaning dataset...")
            # Fill numerical columns with mean, categorical with mode
            for column in df.columns:
                if df[column].dtype in ['float64', 'int64']:
                    df[column].fillna(df[column].mean(), inplace=True)
                else:
                    df[column].fillna(df[column].mode()[0], inplace=True)
            print("Dataset cleaned!")
        else:
            print("\nNo missing values found. Dataset is clean!")
            
        return df
        
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return None

def basic_data_analysis(df):
    """
    Task 2: Basic Data Analysis
    """
    print("\n" + "=" * 50)
    print("TASK 2: BASIC DATA ANALYSIS")
    print("=" * 50)
    
    # Basic statistics
    print("Basic statistics for numerical columns:")
    print(df.describe())
    
    # Statistics by species
    print("\nStatistics grouped by species:")
    species_stats = df.groupby('species').describe()
    print(species_stats)
    
    # Mean of numerical columns by species
    print("\nMean values by species:")
    species_means = df.groupby('species').mean()
    print(species_means)
    
    # Additional analysis - correlation
    print("\nCorrelation matrix:")
    numerical_df = df.select_dtypes(include=[np.number])
    correlation_matrix = numerical_df.corr()
    print(correlation_matrix)
    
    # Interesting findings
    print("\n" + "=" * 50)
    print("INTERESTING FINDINGS:")
    print("=" * 50)
    
    # Find which species has the largest sepal length
    max_sepal_length = df.loc[df['sepal length (cm)'].idxmax()]
    print(f"Largest sepal length: {max_sepal_length['sepal length (cm)']} cm (Species: {max_sepal_length['species']})")
    
    # Find which species has the smallest petal length
    min_petal_length = df.loc[df['petal length (cm)'].idxmin()]
    print(f"Smallest petal length: {min_petal_length['petal length (cm)']} cm (Species: {min_petal_length['species']})")
    
    # Compare means between species
    print("\nKey differences between species:")
    for column in ['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)']:
        setosa_mean = df[df['species'] == 'setosa'][column].mean()
        versicolor_mean = df[df['species'] == 'versicolor'][column].mean()
        virginica_mean = df[df['species'] == 'virginica'][column].mean()
        
        print(f"{column}:")
        print(f"  Setosa: {setosa_mean:.2f} cm")
        print(f"  Versicolor: {versicolor_mean:.2f} cm")
        print(f"  Virginica: {virginica_mean:.2f} cm")
        
    return species_means, correlation_matrix

def create_visualizations(df, species_means, correlation_matrix):
    """
    Task 3: Data Visualization
    """
    print("\n" + "=" * 50)
    print("TASK 3: DATA VISUALIZATION")
    print("=" * 50)
    
    # Create a figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Iris Dataset Analysis - Comprehensive Visualizations', fontsize=16, fontweight='bold')
    
    # 1. Line Chart - Trends in measurements across species
    print("Creating Line Chart...")
    plt.subplot(2, 2, 1)
    features = ['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)']
    x_pos = np.arange(len(features))
    
    for species in df['species'].unique():
        species_data = df[df['species'] == species]
        means = [species_data[feature].mean() for feature in features]
        plt.plot(x_pos, means, marker='o', linewidth=2, label=species)
    
    plt.title('Average Measurements by Species', fontweight='bold')
    plt.xlabel('Measurement Type')
    plt.ylabel('Average Value (cm)')
    plt.xticks(x_pos, [f.replace(' (cm)', '') for f in features], rotation=45)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 2. Bar Chart - Comparison of average petal length across species
    print("Creating Bar Chart...")
    plt.subplot(2, 2, 2)
    petal_length_means = df.groupby('species')['petal length (cm)'].mean()
    colors = ['lightcoral', 'lightblue', 'lightgreen']
    
    bars = plt.bar(petal_length_means.index, petal_length_means.values, color=colors, alpha=0.7)
    plt.title('Average Petal Length by Species', fontweight='bold')
    plt.xlabel('Species')
    plt.ylabel('Average Petal Length (cm)')
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f} cm',
                ha='center', va='bottom')
    
    plt.grid(True, alpha=0.3)
    
    # 3. Histogram - Distribution of sepal length
    print("Creating Histogram...")
    plt.subplot(2, 2, 3)
    
    for species in df['species'].unique():
        species_data = df[df['species'] == species]
        plt.hist(species_data['sepal length (cm)'], alpha=0.6, label=species, bins=15)
    
    plt.title('Distribution of Sepal Length by Species', fontweight='bold')
    plt.xlabel('Sepal Length (cm)')
    plt.ylabel('Frequency')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 4. Scatter Plot - Relationship between sepal length and petal length
    print("Creating Scatter Plot...")
    plt.subplot(2, 2, 4)
    
    colors = {'setosa': 'red', 'versicolor': 'blue', 'virginica': 'green'}
    
    for species in df['species'].unique():
        species_data = df[df['species'] == species]
        plt.scatter(species_data['sepal length (cm)'], 
                   species_data['petal length (cm)'], 
                   c=colors[species], 
                   label=species, 
                   alpha=0.6,
                   s=50)
    
    plt.title('Sepal Length vs Petal Length', fontweight='bold')
    plt.xlabel('Sepal Length (cm)')
    plt.ylabel('Petal Length (cm)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # Additional Visualization: Correlation Heatmap
    print("Creating Additional Visualization: Correlation Heatmap...")
    plt.figure(figsize=(8, 6))
    sns.heatmap(correlation_matrix, 
                annot=True, 
                cmap='coolwarm', 
                center=0,
                square=True,
                fmt='.2f')
    plt.title('Correlation Matrix of Numerical Features', fontweight='bold')
    plt.tight_layout()
    plt.show()
    
    # Additional Visualization: Box plots for all features
    print("Creating Additional Visualization: Box Plots...")
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    features = ['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)']
    
    for i, feature in enumerate(features):
        row, col = i // 2, i % 2
        df.boxplot(column=feature, by='species', ax=axes[row, col])
        axes[row, col].set_title(f'Distribution of {feature}')
        axes[row, col].set_ylabel('cm')
    
    fig.suptitle('Feature Distributions by Species', fontweight='bold')
    plt.tight_layout()
    plt.show()

def main():
    """
    Main function to run the complete analysis
    """
    print("IRIS DATASET ANALYSIS WITH PANDAS AND MATPLOTLIB")
    print("=" * 60)
    
    # Task 1: Load and explore dataset
    df = load_and_explore_dataset()
    
    if df is not None:
        # Task 2: Basic data analysis
        species_means, correlation_matrix = basic_data_analysis(df)
        
        # Task 3: Data visualization
        create_visualizations(df, species_means, correlation_matrix)
        
        print("\n" + "=" * 60)
        print("ANALYSIS COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        print("\nSUMMARY OF FINDINGS:")
        print("1. Setosa species generally have smaller petals but wider sepals")
        print("2. Virginica species tend to have the largest measurements")
        print("3. Strong positive correlation exists between petal length and petal width")
        print("4. Each species forms distinct clusters in the feature space")
        print("5. The dataset is well-balanced with 50 samples per species")
        
    else:
        print("Failed to load dataset. Please check the file path and try again.")

if __name__ == "__main__":
    main()
