# Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set style for better looking plots
sns.set(style="whitegrid")

# Task 1: Load and Explore the Dataset
try:
    # Load the dataset (assuming it's in the same directory)
    titanic_df = pd.read_csv('titanic.csv')  # You may need to adjust the file name
    
    # Display the first few rows
    print("First 5 rows of the dataset:")
    print(titanic_df.head())

    # Explore the structure of the dataset
    print("\nDataset information:")
    print(titanic_df.info())

    # Check for missing values
    print("\nMissing values in each column:")
    print(titanic_df.isnull().sum())

    # Clean the dataset
    # Fill missing ages with median age
    titanic_df['Age'].fillna(titanic_df['Age'].median(), inplace=True)
    
    # Fill missing embarked with mode (most common value)
    titanic_df['Embarked'].fillna(titanic_df['Embarked'].mode()[0], inplace=True)
    
    # Drop Cabin as it has too many missing values
    titanic_df.drop('Cabin', axis=1, inplace=True)
    
    print("\nAfter cleaning - missing values:")
    print(titanic_df.isnull().sum())

except FileNotFoundError:
    print("Error: Titanic dataset file not found. Please ensure 'titanic.csv' is in your directory.")
except Exception as e:
    print(f"An error occurred: {str(e)}")

# Task 2: Basic Data Analysis
# Compute basic statistics for numerical columns
print("\nBasic statistics for numerical columns:")
print(titanic_df.describe())

# Group by Pclass (passenger class) and compute mean survival rate and fare
print("\nMean survival rate and fare by passenger class:")
print(titanic_df.groupby('Pclass').agg({'Survived': 'mean', 'Fare': 'mean'}))

# Additional interesting findings
print("\nAdditional findings:")
# Survival rate by gender
gender_survival = titanic_df.groupby('Sex')['Survived'].mean()
print(f"Female survival rate: {gender_survival['female']:.2%}")
print(f"Male survival rate: {gender_survival['male']:.2%}")

# Average age of survivors vs non-survivors
age_comparison = titanic_df.groupby('Survived')['Age'].mean()
print(f"Average age of survivors: {age_comparison[1]:.1f} years")
print(f"Average age of non-survivors: {age_comparison[0]:.1f} years")

# Task 3: Data Visualization
plt.figure(figsize=(15, 12))

# 1. Line chart showing survival rate by age
plt.subplot(2, 2, 1)
age_survival = titanic_df.groupby(pd.cut(titanic_df['Age'], bins=range(0, 85, 5)))['Survived'].mean()
age_survival.plot(kind='line', marker='o', color='teal')
plt.title('Survival Rate by Age Group')
plt.xlabel('Age Group')
plt.ylabel('Survival Rate')
plt.xticks(rotation=45)

# 2. Bar chart showing survival rate by passenger class
plt.subplot(2, 2, 2)
sns.barplot(x='Pclass', y='Survived', data=titanic_df, palette='viridis')
plt.title('Survival Rate by Passenger Class')
plt.xlabel('Passenger Class')
plt.ylabel('Survival Rate')

# 3. Histogram of passenger ages
plt.subplot(2, 2, 3)
titanic_df['Age'].plot(kind='hist', bins=20, color='skyblue', edgecolor='black')
plt.title('Distribution of Passenger Ages')
plt.xlabel('Age')
plt.ylabel('Number of Passengers')

# 4. Scatter plot of Age vs Fare colored by Survival
plt.subplot(2, 2, 4)
plt.scatter(titanic_df['Age'], titanic_df['Fare'], 
            c=titanic_df['Survived'], alpha=0.6, cmap='coolwarm')
plt.colorbar(label='Survived (0=No, 1=Yes)')
plt.title('Age vs Fare (Colored by Survival)')
plt.xlabel('Age')
plt.ylabel('Fare')
plt.yscale('log')  # Using log scale due to some very high fares

plt.tight_layout()
plt.show()

# Additional visualizations with Seaborn
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
sns.boxplot(x='Pclass', y='Age', hue='Survived', data=titanic_df, palette='Set2')
plt.title('Age Distribution by Class and Survival')

plt.subplot(1, 2, 2)
sns.countplot(x='Sex', hue='Survived', data=titanic_df, palette='pastel')
plt.title('Survival Count by Gender')

plt.tight_layout()
plt.show()

# Findings and Observations
print("\nKey Findings and Observations:")
print("1. Survival Rates:")
print(f"   - Overall survival rate: {titanic_df['Survived'].mean():.2%}")
print(f"   - 1st class had highest survival rate ({titanic_df[titanic_df['Pclass']==1]['Survived'].mean():.2%})")
print(f"   - Females had much higher survival rate ({gender_survival['female']:.2%}) than males ({gender_survival['male']:.2%})")

print("\n2. Age Distribution:")
print("   - Most passengers were between 20-40 years old")
print("   - Children (especially under 10) had higher survival rates")
print(f"   - Survivors were slightly younger on average ({age_comparison[1]:.1f} vs {age_comparison[0]:.1f} years)")

print("\n3. Fare Insights:")
print("   - Higher fares correlated with higher survival rates")
print("   - Some outliers paid extremely high fares (visible in the scatter plot)")

print("\n4. Data Quality:")
print("   - Age had some missing values which we filled with median age")
print("   - Cabin information was mostly missing so we dropped that column")