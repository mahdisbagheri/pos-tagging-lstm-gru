"""Download the official UD English-EWT splits if they are not already present."""
from pathlib import Path
from urllib.request import urlretrieve
FILES = {'train': 'en_ewt-ud-train.conllu', 'dev': 'en_ewt-ud-dev.conllu', 'test': 'en_ewt-ud-test.conllu'}
BASE_URL = 'https://raw.githubusercontent.com/UniversalDependencies/UD_English-EWT/master/'

def ensure_ewt_data(folder='data'):
    """Return the official data paths, downloading missing files automatically."""
    root = Path(folder)
    root.mkdir(parents=True, exist_ok=True)
    result = {}
    for split, filename in FILES.items():
        path = root / filename
        if not path.is_file():
            try:
                urlretrieve(BASE_URL + filename, str(path))
            except Exception as exc:
                path.unlink(missing_ok=True)
                raise RuntimeError(f'Unable to download {filename} from the official UD English-EWT repository.') from exc
        if path.stat().st_size < 1024:
            raise ValueError(f'Invalid or incomplete official dataset file: {path}')
        result[split] = path
    return result
