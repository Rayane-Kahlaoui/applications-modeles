"""Préparation reproductible et non destructive du bundle V3.1."""
import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import zipfile


def safe_name(name):
    p = PurePosixPath(name)
    if p.is_absolute() or '..' in p.parts or '\\' in name or ':' in name:
        raise ValueError(f'Chemin ZIP interdit : {name}')
    return p


def prepare(source, destination):
    destination.mkdir(parents=True, exist_ok=True)
    inventory = []
    with zipfile.ZipFile(source) as outer:
        nested_names = [n for n in outer.namelist() if n.endswith('/NEU_V31_validation.zip')]
        if len(nested_names) != 1:
            raise ValueError('Une unique archive de validation est nécessaire')
        with zipfile.ZipFile(io.BytesIO(outer.read(nested_names[0]))) as inner:
            manifest = json.loads(inner.read('selection.json'))
            for label, archive in [('outer', outer), ('validation', inner)]:
                for entry in archive.infolist():
                    safe_name(entry.filename)
                    if entry.is_dir():
                        continue
                    payload = archive.read(entry)
                    sha = hashlib.sha256(payload).hexdigest()
                    inventory.append(dict(archive=label, name=entry.filename, size=len(payload), sha256=sha))
                    target = None
                    if label == 'validation':
                        target = destination / entry.filename
                        expected = manifest.get('weights_sha256', {}).get(entry.filename)
                        if expected and sha != expected:
                            raise ValueError(f'Poids corrompus : {entry.filename}')
                    elif entry.filename.startswith('cache/') and Path(entry.filename).suffix in {'.json', '.jsonl', '.csv'}:
                        target = destination / 'experiment_metadata' / entry.filename
                    elif '/workers/' in entry.filename and entry.filename.endswith('.py'):
                        target = destination / 'training_sources' / Path(entry.filename).name
                    if target is not None:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        if target.exists() and target.read_bytes() != payload:
                            raise FileExistsError(f'Refus de remplacer un fichier différent : {target}')
                        target.write_bytes(payload)
    (destination / 'inventory.json').write_text(json.dumps(inventory, indent=2), encoding='utf8')
    (destination / 'registry.json').write_text(json.dumps(manifest['models'], indent=2), encoding='utf8')
    print(f'{len(inventory)} fichiers inventoriés ; {len(manifest["models"])} modèles enregistrés')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--destination', type=Path, default=Path(__file__).parent / 'artefacts/neu_det')
    args = parser.parse_args()
    prepare(args.archive, args.destination)
