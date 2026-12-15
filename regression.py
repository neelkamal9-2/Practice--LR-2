import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline

# 1. Load the dataset
df = pd.read_csv('regression - polynomial regression.csv')

# 2. Rename columns for cleaner code
df = df.rename(columns={
    'Hours Studied (X)': 'hours_studied',
    'Exam Score (Y)': 'exam_score',
    'Vibe Check (Notes Just for Context)': 'vibe_check'
})

# 3. Data quality checks (missing values & duplicates)
df = df.dropna().drop_duplicates()

# 4. Sort by feature (important for clean curve plotting later)
df = df.sort_values(by='hours_studied').reset_index(drop=True)

# 5. Select Features (X) and Target (y)
# Drop 'Observation' (ID) and 'vibe_check' (qualitative text notes)
X = df[['hours_studied']]  # Keep as 2D DataFrame for scikit-learn
y = df['exam_score']

# 6. Train-Test Split (80% train, 20% test)
# Note: With only 25 rows, you can also train on the full dataset (X, y) 
# if you only want to visualize the curve fit.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 7. Create Polynomial Features (Example for Degree 2 and Degree 3)
# StandardScaler is included to normalize x, x^2, and x^3 scales
poly_degree = 2  # Change to 1, 2, or 3 as needed

preprocessor = make_pipeline(
    PolynomialFeatures(degree=poly_degree, include_bias=False),
    StandardScaler()
)

X_train_poly = preprocessor.fit_transform(X_train)
X_test_poly = preprocessor.transform(X_test)

print("Preprocessed feature shape:", X_train_poly.shape)
print("Sample transformed features (x, x^2 scaled):\n", X_train_poly[:5])