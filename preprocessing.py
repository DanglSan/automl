from dataclasses import dataclass
from typing import List

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from data_utils import MACHINE_ID

DROP_COLUMNS = [
    "PuaMode",
    "Census_ProcessorClass",
    "DefaultBrowsersIdentifier",
    "Census_IsFlightingInternal",
    "Census_InternalBatteryType",
    "Census_ThresholdOptIn",
    "Census_IsWIMBootEnabled",
    "IsBeta",
    "AutoSampleOptIn",
    "PuaMode",
    "Census_IsPortableOperatingSystem",
    "Census_DeviceFamily",
    "UacLuaenable",
    "Census_IsVirtualDevice",
    MACHINE_ID,
]


# Чтобы не использовать ColumnTransformer, который надо настраивать,
# чтобы сохранить pandas.DataFrame на выходе
class DropColumsTransformer(BaseEstimator, TransformerMixin):
    """
    Простой трансформер для удаления колонок

    Attributes:
        columns_ (List[str]): список удаляемых колонок.
    """

    def __init__(self, columns):
        self.columns_ = columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        return X.drop(columns=self.columns_)


class AddCustomFeaturesTransformer(BaseEstimator, TransformerMixin):
    """
    Трансформер для добавления кастомных фичей, описанных в EDA

    Attributes:
        is_fitted_ (bool): sklearn.Pipeline по наличию поля c _ на конце
            определяет, что был вызван fit. Поле нужно только для отсутсвия
            предупреждений о невызванном fit.
    """

    def __init__(self):
        self.is_fitted_ = True

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()

        X["screen_size"] = (
            X["Census_InternalPrimaryDisplayResolutionHorizontal"]
            * X["Census_InternalPrimaryDisplayResolutionVertical"]
        )
        X["system_disk_share"] = (
            X["Census_SystemVolumeTotalCapacity"] / X["Census_PrimaryDiskTotalCapacity"]
        )
        X["RAM_disk_share"] = (
            X["Census_TotalPhysicalRAM"] / X["Census_SystemVolumeTotalCapacity"]
        )
        X["enabled_av_share"] = X["AVProductsEnabled"] / X["AVProductsInstalled"]

        X["Census_InternalBatteryNumberOfCharges"] = X[
            "Census_InternalBatteryNumberOfCharges"
        ].where(X["Census_InternalBatteryNumberOfCharges"] < 1e9)

        return X


@dataclass
class VersionParams:
    parts_for_columns: List[int]
    multipliers: List[int]


class VersionsTransformer(BaseEstimator, TransformerMixin):
    """
    Трансформер для преобразования колонок с версиями. Создает:
        - отдельные колонки для частей версии разных уровней
        (часть1.часть2.часть3.часть4)
        - численное представление версии
        - колонки с попарной разностью численных представлений версий

    Attributes:
        add_parts_for (Set[str]): список имен колонок версий, для которых нужно
            создать колонки отдельных частей версии.
        add_united_for (Set[str]): список имен колонок версий, для которых нужно
            посчитать версию одним числом.
        add_diff_for (Set[str]): список имен колонок версий, для которых нужно
            создать колонки попарной разницы численных представлений версий.
        version_to_params_ (Dict[str, VersionParams]): параметры создания новых
            колонок, выведенные в ходе EDA.
    """

    def __init__(self, add_parts_for, add_united_for, add_diff_for):
        self.add_parts_for = set(add_parts_for)
        self.add_united_for = set(add_united_for)
        self.add_diff_for = set(add_diff_for)

        self.version_to_params_ = {
            "EngineVersion": VersionParams(
                parts_for_columns=[2, 3], multipliers=[0, 0, 100, 1]
            ),
            "AppVersion": VersionParams(
                parts_for_columns=[1, 2, 3],
                multipliers=[0, 1e10, 100000, 1],
            ),
            "AvSigVersion": VersionParams(
                parts_for_columns=[1, 2], multipliers=[0, 1e5, 1, 0]
            ),
            "Census_OSVersion": VersionParams(
                parts_for_columns=[0, 1],
                multipliers=[1e12, 1e10, 1e5, 1],
            ),
        }

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()

        united_needed = self.add_united_for | self.add_diff_for
        united_tmp = {}
        for column, params in self.version_to_params_.items():
            if column not in X.columns:
                continue

            tmp = X[column].str.split(".", expand=True).astype(int)

            if column in self.add_parts_for:
                for idx in params.parts_for_columns:
                    X[f"{column}__{idx}"] = tmp[idx]

            if column in united_needed:
                united = 0
                for idx, coef in enumerate(params.multipliers):
                    united += coef * tmp[idx]

                if column in self.add_united_for:
                    X[f"{column}__united"] = united
                else:
                    united_tmp[column] = united

        diff_columns = sorted(self.add_diff_for)
        for i, column1 in enumerate(diff_columns):
            for column2 in diff_columns[i + 1 :]:
                u1 = (
                    X[f"{column1}__united"]
                    if column1 in self.add_united_for
                    else united_tmp[column1]
                )
                u2 = (
                    X[f"{column2}__united"]
                    if column2 in self.add_united_for
                    else united_tmp[column2]
                )

                X[f"{column1}_{column2}__diff"] = u1 - u2

        return X


class LowercaseCategoryTransformner(BaseEstimator, TransformerMixin):
    """
    Трансформер для преобразования строковых категориальных фичей к нижнему
    регистру.

    Attributes:
        include_dtype (Set[str]): типы колонок, которые будут преобразованы.
        cat_cols_ (List[str]): список имен колонок, которые нужно преобразовать,
            определяется после вызова fit.
    """

    def __init__(self, include_dtype=("category",)):
        self.include_dtype = include_dtype
        self.cat_cols_ = None

    def fit(self, X, y=None):
        self.cat_cols_ = X.select_dtypes(include=self.include_dtype).columns.tolist()
        return self

    def transform(self, X):
        X = X.copy()

        for column in self.cat_cols_:
            X[column] = (
                X[column]
                .astype(str)
                .str.lower()
                .where(X[column].notna())
                .astype("category")
            )

        return X


class AddIsNaNTransformer(BaseEstimator, TransformerMixin):
    """
    Трансформер, добавляющий бинарную колокну - является ли

    Attributes:
        include_dtype (Set[str]): типы колонок, которые будут преобразованы.
        cat_cols_ (List[str]): список имен колонок, которые нужно преобразовать,
            определяется после вызова fit.
    """

    def __init__(self, min_share=0.01, max_share=0.99, columns=None):
        self.min_share = min_share
        self.max_share = max_share
        self.columns_ = columns

    def fit(self, X, y=None):
        if self.columns_ is not None:
            return self

        nan_share = X.isna().mean()
        self.columns_ = nan_share[
            (nan_share >= self.min_share) & (nan_share <= self.max_share)
        ].index.tolist()

        return self

    def transform(self, X):
        X = X.copy()

        for column in self.columns_:
            X[f"{column}__is_nan"] = X[column].isna().astype("int8")

        return X


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """
    Трансформер для кодирования часточности значения категориальной фичи

    Attributes:
        columns (Optional[Set[str]]): список имен колонок, для которых нужно
            посчитать частотность.
        normalize (bool): нормализовывать ли частотность.
        fill_na_value (bool): заполнять ли частоту для nan значений
        freq_maps_ (Dict[str, Dict[str, float]]): частотность значений
    """

    def __init__(
        self,
        columns=None,
        normalize=True,
        fill_na_value=False,
    ):
        self.columns = columns
        self.normalize = normalize
        self.fill_na_value = fill_na_value
        self.freq_maps_ = None

    def fit(self, X, y=None):
        if self.columns is None:
            self.columns = X.select_dtypes(include=["category"]).columns.tolist()

        self.freq_maps_ = {}
        for column in self.columns:
            value_counts = X[column].value_counts(
                dropna=False, normalize=self.normalize
            )
            self.freq_maps_[column] = value_counts

        return self

    def transform(self, X):
        X = X.copy()

        for column in self.columns:
            mapped = X[column].map(self.freq_maps_[column])
            if self.fill_na_value:
                mapped = mapped.fillna(0.0)

            X[f"{column}__freq"] = mapped.astype("float32")

        return X


class NullableCategoricalColumnsTransformer(BaseEstimator, TransformerMixin):
    """
    Трансформер для преобразования категориальных фичей с nan к str.

    Attributes:
        categorical_columns (Set[str]): список имен категориальных колонок
        transform_columns_ (List[str]): список имен колонок, которые нужно
            преобразовать, определяется после вызова fit.
    """

    def __init__(self, categorical_columns):
        self.categorical_columns = categorical_columns
        self.transform_columns_ = None

    def fit(self, X, y=None):
        self.transform_columns_ = (
            X[self.categorical_columns]
            .select_dtypes(include=["float32", "float64", "category", "object"])
            .columns.tolist()
        )

        return self

    def transform(self, X):
        X = X.copy()

        for column in self.transform_columns_:
            X[column] = X[column].astype("str")

        return X
