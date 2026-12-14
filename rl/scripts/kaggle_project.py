"""Select this checkout's single Kaggle credential before importing the host CLI or API."""
import os
from pathlib import Path


def configure():
    root = Path(__file__).resolve().parents[2]
    directory = root / '.kaggle'
    token = directory / 'access_token'
    if not token.is_file() or not token.read_bytes().strip():
        raise SystemExit(f'Missing project Kaggle token at {token}.')
    if any((directory / name).exists() for name in ('kaggle.json', 'credentials.json')):
        raise SystemExit('Only access_token may supply Kaggle credentials in this checkout.')
    for name in list(os.environ):
        if name.startswith('KAGGLE_'):
            del os.environ[name]
    os.environ['KAGGLE_CONFIG_DIR'] = str(directory)
    os.environ['KAGGLE_API_TOKEN'] = str(token)
    # The SDK otherwise looks for OAuth credentials in the user's home when a token expires.
    from kagglesdk import KaggleCredentials
    KaggleCredentials.DEFAULT_CREDENTIALS_FILE = str(directory / 'credentials.json')
    bindir = str(root / 'scripts' / 'kaggle-bin')
    paths = os.get_exec_path()
    if paths[0] != bindir:
        os.environ['PATH'] = os.pathsep.join([bindir, *paths])
