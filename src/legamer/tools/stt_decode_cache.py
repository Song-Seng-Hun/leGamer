"""Private cache of serialized STT rows before timestamp/scene processing."""
from hashlib import sha256
from importlib.metadata import version
import json
import os
import platform

from ..core.atomic_json import write_json_atomic
from .stt_decode_index import DecodeIndex
from .stt_model_hash import file_sha256, cached_weight_sha256

_MODEL_FILES = ('model.bin', 'config.json', 'tokenizer.json', 'preprocessor_config.json',
                'vocabulary.json', 'vocabulary.txt', 'shared_vocabulary.json', 'shared_vocabulary.txt')


def _json(value, *, sort_keys=True):
    return json.dumps(value, sort_keys=sort_keys, separators=(',', ':'), allow_nan=False).encode()


def _file_state(path):
    stat = path.stat()
    return stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


class RawDecodeCache:
    def __init__(self, folder):
        self.folder = folder
        self.index = DecodeIndex(folder)
        self.identity = None

    def _key(self, samples, options):
        key = sha256(self.identity)
        key.update(_json((samples.shape, samples.dtype.str, options)))
        key.update(memoryview(samples if samples.flags.c_contiguous else samples.copy()).cast('B'))
        return key

    def _read_rows(self, key):
        hit = self.index.read(key=key)
        if hit is not None:
            return hit
        path = self.folder / f'{key.hex()}.json'
        if path.is_symlink():
            return None
        try:
            record = json.loads(path.read_bytes())
            rows = record['rows']
            if isinstance(rows, list):
                payload = _json(rows)
                if record['sha256'] == sha256(key + payload).hexdigest():
                    self.index.store(key, _json(rows, sort_keys=False))
                    return rows
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return None

    def _source_key(self, source, options):
        return sha256(_json(('source-range-v1', source, options)) + self.identity).digest()

    def source_identity(self):
        return self.identity

    def read_source_ranges(self, sources, options):
        if self.identity is None or self.folder.is_symlink():
            return {}
        aliases = {key: self._source_key(source, options) for key, source in sources.items()}
        found = self.index.read_aliases(aliases.values())
        return {key: found[alias] for key, alias in aliases.items() if alias in found}

    def rows(self, samples, options, decode, *, source=None, links=None):
        # Source lookups receive a callable so PCM is only read if the alias misses.
        if self.folder.is_symlink():
            return decode(samples() if source is not None else samples, options)
        if source is not None:
            if self.identity is not None:
                alias = self._source_key(source, options)
                hit = self.index.read(alias=alias)
                if hit is not None:
                    return hit
                path = self.folder / 'source-ranges-v1' / f'{alias.hex()}.json'
                if not path.parent.is_symlink() and not path.is_symlink():
                    try:
                        record = json.loads(path.read_bytes())
                        key = bytes.fromhex(record['pcm_key'])
                        if len(key) == 32 and record['sha256'] == sha256(alias + key).hexdigest():
                            hit = self._read_rows(key)
                            if hit is not None:
                                if links is not None:
                                    links.append((alias, key))
                                return hit
                    except (OSError, ValueError, KeyError, TypeError):
                        pass
            samples = samples()
        previous = self.identity
        key = self._key(samples, options).digest() if previous is not None else None
        if key is not None:
            hit = self._read_rows(key)
            if hit is not None:
                if links is not None and source is not None:
                    links.append((self._source_key(source, options), key))
                return hit
        rows = decode(samples, options)
        if self.identity is None:
            return rows
        if previous != self.identity:
            key = self._key(samples, options).digest()
        try:
            stored = self.index.store(key, _json(rows, sort_keys=False))
        except (TypeError, ValueError):
            return rows
        if stored and links is not None and source is not None:
            links.append((self._source_key(source, options), key))
        return rows

    def publish_source_ranges(self, links):
        self.index.publish(links)


SENSEVOICE_MODEL_FILES = ('config.yaml', 'configuration.json', 'model.pt', 'am.mvn',
                         'chn_jpn_yue_eng_ko_spectok.bpe.model')


class SenseVoiceDecodeCache(RawDecodeCache):
    def __init__(self, folder, snapshot):
        super().__init__(folder)
        self.files = {}
        if self.folder.is_symlink():
            return
        try:
            packages = ('funasr', 'torch', 'torchaudio', 'numpy', 'sentencepiece', 'PyYAML')
            versions = {package: version(package) for package in packages}
            pins = {}
            for name in SENSEVOICE_MODEL_FILES:
                path = snapshot / name
                self.files[path] = _file_state(path)
                pins[name] = (cached_weight_sha256(path, folder)
                              if name == 'model.pt' else file_sha256(path))
            if self._snapshot_matches():
                host = (platform.node(), platform.processor(), platform.machine(), platform.version(),
                        platform.python_version())
                switches = {key: value for key, value in os.environ.items()
                            if key.startswith(('OMP_', 'MKL_', 'ONEDNN_', 'DNNL_', 'TORCH_'))}
                self.identity = _json(('sensevoice-cpu-v1', pins, versions, host, switches))
        except (OSError, LookupError):
            pass  # Decode directly if a stable snapshot or package identity is unavailable.

    def _snapshot_matches(self):
        try:
            return all(_file_state(path) == state for path, state in self.files.items())
        except OSError:
            return False

    def source_identity(self):
        if self.identity is not None and not self._snapshot_matches():
            self.identity = None
        return self.identity

    def rows(self, samples, options, decode, *, source=None, links=None):
        self.source_identity()

        def decode_checked(audio, settings):
            rows = decode(audio, settings)
            self.source_identity()
            return rows

        return super().rows(samples, options, decode_checked, source=source, links=links)


class WhisperDecodeCache(RawDecodeCache):
    def __init__(self, folder, snapshot, *, lazy_cpu=False):
        super().__init__(folder)
        self._receipt = None
        self.files = {}
        self.pins = {}
        try:
            for name in _MODEL_FILES:
                path = snapshot/name
                if name not in _MODEL_FILES[:3] and not path.exists():
                    continue
                self.files[path] = _file_state(path)
                self.pins[name] = (cached_weight_sha256(path, folder)
                                   if name == 'model.bin' else file_sha256(path))
        except OSError:
            self.pins.clear()

        try:
            self._versions = {package:version(package) for package in ('faster-whisper', 'ctranslate2', 'numpy', 'tokenizers')}
            if not lazy_cpu or not self._snapshot_matches() or self.folder.is_symlink():
                return
            host = (platform.node(), platform.processor(), platform.machine(), platform.version())
            switches = {key: value for key, value in os.environ.items() if key.startswith('CT2_')}
            binding = _json((1, self.pins, self._versions, host, switches, os.environ.get('CUDA_VISIBLE_DEVICES')))
            key = sha256(binding).hexdigest()
            receipt = self.folder/'cpu-runtime-v1'/f'{key}.json'
            if receipt.parent.is_symlink() or receipt.is_symlink():
                return
            self._receipt = receipt
            self._binding = binding
            record = json.loads(receipt.read_bytes())
            runtime = record['runtime']
            if (isinstance(runtime, list) and len(runtime) == 6 and runtime[2] == 'cpu'
                and record['sha256'] == self._runtime_checksum(runtime)):
                self.identity = _json((1, self.pins, self._versions, runtime))
        except (OSError, LookupError, TypeError, ValueError):
            pass

    def _runtime_checksum(self, runtime):
        return sha256(self._binding+_json(runtime)).hexdigest()

    def _snapshot_matches(self):
        return bool(self.pins) and all(_file_state(path) == state for path, state in self.files.items())

    def bind(self, backend):
        self.identity = None
        try:
            if not self._snapshot_matches():
                return
            runtime = (platform.node(), platform.processor(), backend.device, backend.device_index,
                       backend.compute_type, os.environ.get('CUDA_VISIBLE_DEVICES'))
            self.identity = _json((1, self.pins, self._versions, runtime))
            if self._receipt is not None and backend.device == 'cpu':
                self._receipt.parent.mkdir(parents=True, exist_ok=True)
                write_json_atomic(self._receipt, dict(runtime=runtime, sha256=self._runtime_checksum(runtime)))
        except (OSError, LookupError, AttributeError, TypeError, ValueError):
            pass
