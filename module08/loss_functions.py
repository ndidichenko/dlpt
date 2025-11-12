import os
import requests
from zipfile import ZipFile

import torch
import numpy as np


def download_file(url, save_name):
    """
    "Download and save the file."

    arguments:
    url (str): URL path of the file.
    save_name: (str): file path to save the downloaded file.
    """
    file = requests.get(url)
    open(save_name, 'wb').write(file.content)
    print(f"Downloaded {save_name}...")
    return


def unzip(zip_file_path=None):
    """
    "Unzip the file"

    arguments:
    zip_file_path (str): The zipped file path

    """
    try:
        with ZipFile(zip_file_path) as z:
            z.extractall("./")
            print(f"Extracted {zip_file_path}...\n")
    except:
        print("Invalid file")

    return


if not os.path.exists('loss_function'):
    download_file(
        'https://www.dropbox.com/s/slmasud3oeodtol/loss_function.zip?dl=1',
        'loss_function.zip'
    )

    unzip('loss_function.zip')


