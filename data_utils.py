from typing import List

import pandas as pd
from tqdm import tqdm

TARGET_NAME = "HasDetections"
MACHINE_ID = "MachineIdentifier"


def get_dtypes():
    """
    Возвращает опредленный в ходе EDA маппинг типов колонок.
    Комментариями около некоторых колонок указаны целочисленные типы Pandas,
    которые поддерживают nan и которые могли бы быть использованы для хранения
    колонок, если бы их поддерживали модели.

    Returns:
        Dict[str, str]: маппинг имя колонки -> тип
    """

    dtypes = {
        "MachineIdentifier": "string",
        "ProductName": "category",
        "EngineVersion": "category",
        "AppVersion": "category",
        "AvSigVersion": "category",
        "IsBeta": "int8",
        "RtpStateBitfield": "float32",  # Int8
        "IsSxsPassiveMode": "int8",
        "DefaultBrowsersIdentifier": "float32",  # Int32
        "AVProductStatesIdentifier": "float32",  # Int32
        "AVProductsInstalled": "float32",  # Int16
        "AVProductsEnabled": "float32",  # Int16
        "HasTpm": "int8",
        "CountryIdentifier": "int16",
        "CityIdentifier": "float32",  # Int32
        "OrganizationIdentifier": "float32",  # Int32
        "GeoNameIdentifier": "float32",  # Int16
        "LocaleEnglishNameIdentifier": "int8",
        "Platform": "category",
        "Processor": "category",
        "OsVer": "category",
        "OsBuild": "int16",
        "OsSuite": "int16",
        "OsPlatformSubRelease": "category",
        "OsBuildLab": "category",
        "SkuEdition": "category",
        "IsProtected": "float32",  # Int8
        "AutoSampleOptIn": "int8",
        "PuaMode": "category",
        "SMode": "float32",  # Int8
        "IeVerIdentifier": "float32",  # Int16
        "SmartScreen": "category",
        "Firewall": "float32",  # Int8
        "UacLuaenable": "float32",  # Int32
        "Census_MDC2FormFactor": "category",
        "Census_DeviceFamily": "category",
        "Census_OEMNameIdentifier": "float32",  # Int32
        "Census_OEMModelIdentifier": "float32",  # Int32
        "Census_ProcessorCoreCount": "float32",  # Int16
        "Census_ProcessorManufacturerIdentifier": "float32",  # Int16
        "Census_ProcessorModelIdentifier": "float32",  # Int32
        "Census_ProcessorClass": "category",
        "Census_PrimaryDiskTotalCapacity": "float32",
        "Census_PrimaryDiskTypeName": "category",
        "Census_SystemVolumeTotalCapacity": "float32",
        "Census_HasOpticalDiskDrive": "int8",
        "Census_TotalPhysicalRAM": "float32",  # Int32
        "Census_ChassisTypeName": "category",
        "Census_InternalPrimaryDiagonalDisplaySizeInInches": "float32",
        "Census_InternalPrimaryDisplayResolutionHorizontal": "float32",
        "Census_InternalPrimaryDisplayResolutionVertical": "float32",
        "Census_PowerPlatformRoleName": "category",
        "Census_InternalBatteryType": "category",
        "Census_InternalBatteryNumberOfCharges": "float32",
        "Census_OSVersion": "category",
        "Census_OSArchitecture": "category",
        "Census_OSBranch": "category",
        "Census_OSBuildNumber": "int16",
        "Census_OSBuildRevision": "int32",
        "Census_OSEdition": "category",
        "Census_OSSkuName": "category",
        "Census_OSInstallTypeName": "category",
        "Census_OSInstallLanguageIdentifier": "float32",  # Int16
        "Census_OSUILocaleIdentifier": "int16",
        "Census_OSWUAutoUpdateOptionsName": "category",
        "Census_IsPortableOperatingSystem": "int8",
        "Census_GenuineStateName": "category",
        "Census_ActivationChannel": "category",
        "Census_IsFlightingInternal": "float32",  # Int8
        "Census_IsFlightsDisabled": "float32",  # Int8
        "Census_FlightRing": "category",
        "Census_ThresholdOptIn": "float32",  # Int8
        "Census_FirmwareManufacturerIdentifier": "float32",  # Int32
        "Census_FirmwareVersionIdentifier": "float32",  # Int32
        "Census_IsSecureBootEnabled": "int8",
        "Census_IsWIMBootEnabled": "float32",  # Int8
        "Census_IsVirtualDevice": "float32",  # Int8
        "Census_IsTouchEnabled": "int8",
        "Census_IsPenCapable": "int8",
        "Census_IsAlwaysOnAlwaysConnectedCapable": "float32",  # Int8
        "Wdft_IsGamer": "float32",  # Int8
        "Wdft_RegionIdentifier": "float32",  # Int16
        "HasDetections": "int8",
    }

    return dtypes


def get_binary_columns():
    """
    Возвращает имена бинарных колонок датасета.

    Returns:
        List[str]: список имен колонок
    """
    return [
        "IsBeta",
        "IsSxsPassiveMode",
        "HasTpm",
        "AutoSampleOptIn",
        "Census_HasOpticalDiskDrive",
        "Census_IsPortableOperatingSystem",
        "Census_IsSecureBootEnabled",
        "Census_IsTouchEnabled",
        "Census_IsPenCapable",
    ]


def get_nullable_binary_columns():
    """
    Возвращает имена бинарных колонок датасета, в которых есть пропуски.

    Returns:
        List[str]: список имен колонок
    """
    return [
        "IsProtected",
        "PuaMode",
        "SMode",
        "Firewall",
        "Census_IsFlightingInternal",
        "Census_IsFlightsDisabled",
        "Census_ThresholdOptIn",
        "Census_IsWIMBootEnabled",
        "Census_IsVirtualDevice",
        "Census_IsAlwaysOnAlwaysConnectedCapable",
        "Wdft_IsGamer",
    ]


def get_numeric_columns():
    """
    Возвращает имена численных колонок датасета.

    Returns:
        List[str]: список имен колонок
    """
    return [
        "AVProductsInstalled",
        "AVProductsEnabled",
        "Census_ProcessorCoreCount",
        "Census_PrimaryDiskTotalCapacity",
        "Census_SystemVolumeTotalCapacity",
        "Census_TotalPhysicalRAM",
        "Census_InternalPrimaryDiagonalDisplaySizeInInches",
        "Census_InternalPrimaryDisplayResolutionHorizontal",
        "Census_InternalPrimaryDisplayResolutionVertical",
        "Census_InternalBatteryNumberOfCharges",
    ]


def get_categorical_columns():
    """
    Возвращает имена категориальных колонок датасета.

    Returns:
        List[str]: список имен колонок
    """
    return [
        column
        for column in get_dtypes()
        if column not in get_binary_columns()
        and column not in get_nullable_binary_columns()
        and column not in get_numeric_columns()
        and column != TARGET_NAME
    ]


def concatenate_with_categories(dfs: List[pd.DataFrame]):
    """
    Объединяет датафреймы с категориальными колонками в один. Для колонок с
    типом category объединяет списки категорий, поэтому в итоговом датафрейме
    колонка сохраняет тип category

    Parameters:
        dfs (List[pd.DataFrame]): список датафреймов для объединения

    Returns:
        pd.DataFrame: итоговый датафрейм
    """
    for col in set.intersection(
        *[set(df.select_dtypes(include="category").columns) for df in dfs]
    ):
        uc = pd.api.types.union_categoricals([df[col] for df in dfs])
        for df in dfs:
            df[col] = pd.Categorical(df[col].values, categories=uc.categories)
    return pd.concat(dfs)


def read_data(path, chunksize, take_share, dtypes=None, random_state=42):
    """
    Читает данные из файла чанками, сэмплирует take_share строк из каждого чанка
    и объединяет все выбранные сэмплы в единый датафрейм

    Parameters:
        path (str): пусть до файла с данными
        chunksize (int): размер чанка при чтении
        take_share (float): доля сэмплов, попадающих в результирующий датафрейм
        dtypes (Dict[str, str]): явно заданные типы читаемых колонок датасета
        random_state (int): seed для детерменированного сэмплирования

    Returns:
        pd.DataFrame: итоговый датафрейм
    """
    iterator = pd.read_csv(path, iterator=True, chunksize=chunksize, dtype=dtypes)

    train_parts = []
    for i, chunk in enumerate(iterator):
        part = chunk.sample(frac=take_share, random_state=random_state + i)
        train_parts.append(part)

    return concatenate_with_categories(train_parts)


def create_submission_file(
    predict_func, test_data_path, submision_filename, chunksize=500000, dtypes=None
):
    """
    Читает данные из файла чанками, для каждого чанка вызывает predict_func,
    собирает полученные для каждого чанка предсказания и сохраняет в файл.

    Parameters:
        predict_func (func): Функция, принимающая pd.DataFrame и возвращающая
            одномерный массив предсказаний, сохраняя порядок переданных данных
        test_data_path (str): пусть до файла с данными
        submision_filename (str): имя файла, куда будут сохранены предсказания
        chunksize (int): размер чанка при чтении
        dtypes (Dict[str, str]): явно заданные типы читаемых колонок датасета
    """
    iterator = pd.read_csv(
        test_data_path, iterator=True, chunksize=chunksize, dtype=dtypes
    )

    submission_parts = []
    for chunk in tqdm(iterator):
        chunk_preds = predict_func(chunk)
        submission_part = pd.DataFrame(index=chunk[MACHINE_ID])
        submission_part[TARGET_NAME] = chunk_preds
        submission_parts.append(submission_part)

    submission = pd.concat(submission_parts)
    submission.to_csv(f"submissions/{submision_filename}.csv")
