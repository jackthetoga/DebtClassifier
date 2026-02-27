# build a preprocessing pipeline then send to model for training
# evaluate and save artifacts

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

# pipeline chains any steps together sequentially. Pipeline.fit() will fit each step in order
# benefit: preprocessing and model are a single object
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")), # imputer fills in missing values. median uses the middle value of this column
    ("scaler", StandardScaler()), # subtract mean, divide by std. Every feature is now centered around 0 with std of 1
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="constant", fill_value="missing")), # fill missing values with 'missing'
    ("encoder", OneHotEncoder(handle_unknown="ignore")), # one hot converts categorical column in a vector with 1 hot index
])

#
preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_cols),
    ("cat", categorical_transformer, cat_cols),
])

full_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(class_weight="balanced", max_iter=1000)),
])


full_pipeline.fit(X_train, y_train)
