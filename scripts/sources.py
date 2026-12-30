"""Download selected experiment files directly from the authors' ZIP archives."""
import hashlib
import io
from pathlib import Path
import tempfile
import shutil
import subprocess
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile

BIRDY = "https://zenodo.org/records/4728085/files/BIRDy_Experiment_Data_MDPI.zip"
MERIT = "https://intern.rst.etit.tu-dortmund.de/Typo3/MERIt.zip"
RV = "BIRDy_Experiment_Data_MDPI/Robot_Generated_Data/RV2SQ/"
MEMBERS = {
    "birdy": (BIRDY, [RV+"Experiment_Data/data_RV2SQ_sim_standardNoise.mat",
                      RV+"Trajectory_Data/trajectoryData_RV2SQ.mat"]),
    "merit": (MERIT, [f"TUD01/TUD01_payload_{m}.mat" for m in range(0, 401, 100)]),
}


class RemoteZip(io.BufferedIOBase):
    """Serve ZIP index and member reads over HTTP ranges."""
    def __init__(self, url):
        self.url = url
        self.pos = 0
        self._get("-131072")

    def _get(self, bounds):
        req = Request(self.url, headers={"Range": "bytes="+bounds, "Accept-Encoding": "identity"})
        with urlopen(req, timeout=90) as r:
            if r.status != 206:
                raise OSError(f"{self.url} — HTTP {r.status}, Range недоступен")
            span, size = r.headers["Content-Range"].split("/")
            start, end = map(int, span.split()[1].split("-"))
            self.start, self.size = start, int(size)
            self.block = r.read()
            if len(self.block) != end-start+1:
                raise OSError("Неполный ответ сервера")

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, self.size)[whence] + offset
        if self.pos < 0:
            raise OSError("Некорректная позиция в ZIP")
        return self.pos

    def read(self, n=-1):
        a = self.pos
        b = self.size if n < 0 else min(self.size, a+n)
        if b <= a:
            return b""
        if a < self.start or b > self.start+len(self.block):
            self._get(f"{a}-{min(self.size,max(b,a+4096))-1}")
        if not (self.start <= a and b <= self.start+len(self.block)):
            raise OSError("Сервер вернул неверный диапазон")
        self.pos = b
        return self.block[a-self.start:b-self.start]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(filename):
    return {Path(path): digest for digest, path in
            (line.split() for line in Path('datasets', filename).read_text().splitlines())}


def download(name):
    url, members = MEMBERS[name]
    dest = Path('data/raw', name)
    dest.mkdir(exist_ok=True, parents=True)
    paths = [dest/Path(m).name for m in members]
    hashes = manifest('RAW_SHA256SUMS')
    for path in paths:
        if path.exists() and sha(path) != hashes[path]:
            raise ValueError(f'Проверьте локальный файл {path}')
    if not all(path.exists() for path in paths):
        with RemoteZip(url) as stream, ZipFile(stream) as archive:
            for member, path in zip(members, paths):
                if path.exists():
                    continue
                print(path, flush=True)
                data = archive.read(member)
                if hashlib.sha256(data).hexdigest() != hashes[path]:
                    raise ValueError(f'Изменился исходный файл {member}')
                with tempfile.NamedTemporaryFile(dir=dest, delete=False) as f:
                    f.write(data)
                Path(f.name).replace(path)
    return paths


def prepare(name):
    import numpy as np
    from data import birdy_inputs, merit_inputs
    raw = download(name)
    hashes = manifest('SHA256SUMS')
    folder = Path('datasets', name)
    target, = [f for f in hashes if f.parent == folder and f.suffix == '.npz']
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        result = Path(temp, target.name)
        if name == 'birdy':
            birdy_inputs.export(*raw, path=result)
        else:
            np.savez_compressed(result, **merit_inputs.convert(raw[2]))
        files = {target: result}
        if name == 'merit':
            files.update({folder/'TUD01'/f.name: f for f in raw})
        for dest, src in files.items():
            if sha(src) != hashes[dest]:
                raise ValueError(f'Сборка отличается от эталона. Выполните ./fetch-data {name}')
            if dest.exists() and sha(dest) != hashes[dest]:
                with dest.open('rb') as f:
                    if f.readline(100) != b'version https://git-lfs.github.com/spec/v1\n':
                        raise ValueError(f'Проверьте локальный файл {dest}')
        if Path('.git').exists() and shutil.which('git-lfs'):
            for dest, src in files.items():
                with src.open('rb') as stream:
                    subprocess.run(['git', 'lfs', 'clean'], stdin=stream,
                                   stdout=subprocess.DEVNULL, check=True)
            subprocess.run(['git', 'lfs', 'checkout', '--', *files], check=True)
        else:
            for dest, src in files.items():
                if dest.exists() and sha(dest) == hashes[dest]:
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                staged = Path(temp, dest.name)
                if src != staged:
                    shutil.copyfile(src, staged)
                staged.replace(dest)


if __name__ == '__main__':
    import sys
    for dataset in sys.argv[1:]:
        try:
            prepare(dataset)
        except (OSError, ValueError, KeyError, BadZipFile) as error:
            raise SystemExit(f'{error}\nЗагрузка из GitHub: ./fetch-data {dataset}')
