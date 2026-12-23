import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

NONE_FILL_COLS = [
    'PoolQC', 'MiscFeature', 'Alley', 'Fence', 'FireplaceQu',
    'GarageType', 'GarageFinish', 'GarageQual', 'GarageCond',
    'BsmtQual', 'BsmtCond', 'BsmtExposure', 'BsmtFinType1', 'BsmtFinType2',
    'MasVnrType',
]

ZERO_FILL_COLS = [
    'MasVnrArea',
    'BsmtFinSF1', 'BsmtFinSF2', 'BsmtUnfSF', 'TotalBsmtSF',
    'GarageCars', 'GarageArea', 'BsmtFullBath', 'BsmtHalfBath',
]

QUALITY_COLS = [
    'ExterQual', 'ExterCond', 'BsmtQual', 'BsmtCond', 'HeatingQC',
    'KitchenQual', 'FireplaceQu', 'GarageQual', 'GarageCond', 'PoolQC',
]

QUALITY_MAP = {'None': 0, 'Po': 1, 'Fa': 2, 'TA': 3, 'Gd': 4, 'Ex': 5}

OUTLIER_MIN_AREA = 4000
OUTLIER_MAX_PRICE = 300000


def fill_absent_features(df: pd.DataFrame) -> pd.DataFrame:
    """Заполняет пропуски, которые означают отсутствие объекта: 'None' или 0."""
    df = df.copy()
    df[NONE_FILL_COLS] = df[NONE_FILL_COLS].fillna('None')
    df[ZERO_FILL_COLS] = df[ZERO_FILL_COLS].fillna(0)
    return df


def encode_quality_features(df: pd.DataFrame) -> pd.DataFrame:
    """Переводит шкалы качества (Po-Ex) в числа по порядку."""
    df = df.copy()
    for col in QUALITY_COLS:
        df[col] = df[col].map(QUALITY_MAP)
    return df


def convert_mssubclass_to_category(df: pd.DataFrame) -> pd.DataFrame:
    """Делает MSSubClass категорией: это код типа дома, а не величина."""
    df = df.copy()
    df['MSSubClass'] = df['MSSubClass'].astype(str)
    return df


def remove_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Удаляет большие дома с аномально низкой ценой."""
    outliers = (df['GrLivArea'] > OUTLIER_MIN_AREA) & (df['SalePrice'] < OUTLIER_MAX_PRICE)
    return df[~outliers]


def apply_static_transform(df: pd.DataFrame) -> pd.DataFrame:
    """Применяет преобразования, которым не нужно обучение на данных."""
    df = fill_absent_features(df)
    df = encode_quality_features(df)
    df = convert_mssubclass_to_category(df)
    return df


def build_preprocessor(num_cols: list[str], cat_cols: list[str], cat_encoder: str) -> ColumnTransformer:
    """Собирает обработку числовых и категориальных столбцов."""
    if cat_encoder == 'onehot':
        encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    elif cat_encoder == 'ordinal':
        encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
    else:
        raise ValueError(f'Unknown cat_encoder: {cat_encoder}')

    num_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
    ])
    cat_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', encoder),
    ])

    return ColumnTransformer([
        ('num', num_pipeline, num_cols),
        ('cat', cat_pipeline, cat_cols),
    ])
