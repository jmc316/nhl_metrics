import os
import time

import pandas as pd
import constants as cons


def csvLoad(folder, filename):
    '''
    Standardized universal CSV loading function.

    Parameters:
    folder (str): The folder path where the CSV file is located.
    filename (str): The name of the CSV file to load.

    Returns:
    pd.DataFrame: The loaded CSV data as a pandas DataFrame.
    '''

    filepath = os.path.join(folder, filename)
    dfdata = pd.read_csv(filepath, low_memory=False)

    if cons.season_name_col in dfdata.columns:
        dfdata[cons.season_name_col] = dfdata[cons.season_name_col].astype(str)

    if cons.game_date_col in dfdata.columns:
        dfdata[cons.game_date_col] = pd.to_datetime(dfdata[cons.game_date_col]).dt.date

    return dfdata


def csvSave(dfdata, folder, filename):
    '''
    Standardized universal CSV saving function.

    Parameters:
    dfdata (pd.DataFrame): The DataFrame to save as a CSV file.
    folder (str): The folder path where the CSV file should be saved.
    filename (str): The name of the CSV file to save.

    Returns:
    None
    '''

    try:
        if not os.path.exists(folder):
            os.makedirs(folder)

        filepath = os.path.join(folder, filename)
        dfdata.to_csv(filepath, index=False)

    except Exception as ex:
        print(f'Error saving CSV file: {ex}')


def pklLoad(folder, filename):
    '''
    Standardized universal pickle loading function.

    Parameters:
    folder (str): The folder path where the pickle file is located.
    filename (str): The name of the pickle file to load.

    Returns:
    Any: The loaded pickle data.
    '''

    filepath = os.path.join(folder, filename)
    try:
        data = pd.read_pickle(filepath)
    except PermissionError as ex:
        print(f'Permission error loading pickle file: {ex}')
        time.sleep(5)
        return pklLoad(folder, filename)

    return data


def pklSave(data, folder, filename):
    '''
    Standardized universal pickle saving function.

    Parameters:
    data (Any): The data to save as a pickle file.
    folder (str): The folder path where the pickle file should be saved.
    filename (str): The name of the pickle file to save.

    Returns:
    None
    '''

    try:
        if not os.path.exists(folder):
            os.makedirs(folder)

        filepath = os.path.join(folder, filename)
        pd.to_pickle(data, filepath)

    except Exception as ex:
        print(f'Error saving pickle file: {ex}')


def txtSave(data, folder, filename):
    '''
    Standardized universal TXT saving function.

    Parameters:
    data (list): The list of strings to save as a TXT file.
    folder (str): The folder path where the TXT file should be saved.
    filename (str): The name of the TXT file to save.

    Returns:
    None
    '''

    try:
        if not os.path.exists(folder):
            os.makedirs(folder)

        filepath = os.path.join(folder, filename)
        with open(filepath, 'w') as file:
            for line in data:
                file.write(f"{line}\n")

    except Exception as ex:
        print(f'Error saving txt file: {ex}')

    return data