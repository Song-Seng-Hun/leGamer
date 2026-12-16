"""Validation of published Lumine2 distillation windows."""
import json

from ..core.episode_id import validate_episode_id
from ..tools.stt_model_hash import _on_local_ntfs
from .recorder import digest
from .replay import _required_episode_assets
from .staging import _path, _read_staging_marker
from .staging_asset_cache import archive_stamp
from .video_digests import replay_sidecar_digest
from .video_import import _receipt_checksum


# This exact verification-only change preserves the completion recipe.
# Both checkout newline styles are pinned. Any future source edit gets a new revision.
_EQUIVALENT_SOURCE_DIGESTS = {
    # Revision guards and goal Parquet metadata preserve prior distillation keys.
    "dcb6b6c66ca668b3f6e4bed030e65832caa4d6f6b41ca1c84c5a0198cfda9ac7":
        "55edcddca1a5e9eee4c199304abc44543eb31ef3c74d2e97253ae6b659279e97",
    "b93aa7963a01f293fc2058169a5dab235946c97065c980789c0fcb0c132bb5e0":
        "6b0153230c7ca007480dcc4d14796b4b91dd423407ca803b51b3ddae406bccf3",
    "7e88dbcdae0c3f95913ae9733954fbcaaf8183ebac95502d8af02fc729290b4d":
        "28a06c5fa09cc42a0fd2ac1a0b731a77faa7c83284f5da09b59a6e0606cc054a",
    "7b56c845cfae180f6358102a633a8c1562e4bd2ecf3dd47b534bb7967c467448":
        "d247fdb6427ae0d1337bbe6c927140a1a62e85c35e59e80c06891472024c1448",
    # Optional deployment revision changes only cache identity when selected.
    "373e051f4b72655998f8f177c6530fff182ebadc532d5a6bfbfae119b094d6ee":
        "55edcddca1a5e9eee4c199304abc44543eb31ef3c74d2e97253ae6b659279e97",
    "0db82c6e5cd76f96de67d67084654f631e1f9e401437ce984ae1ad20951d575e":
        "6b0153230c7ca007480dcc4d14796b4b91dd423407ca803b51b3ddae406bccf3",
    # Oversized RGB cache read-only fallback preserves frame and receipt identity.
    "d2d5ec100e0a54e473c92828a1245ba122c60d807963cb04c1ea87a1ffe801e5":
        "4ad9d7117d51a05b598ec782885379c18efcc7ff136f7f1df235063b101b7e20",
    "b5635993be8dbffa29fcee9c84f3a8ec13335c71e9417afa06e0d7fac69e96c4":
        "5460fad6c19f8c81d123a0222fb4a001d3d20b6bc0277a5c3e268207771dbb6b",
    "3128568b7d2a707005a73d0161f92e1531389ff7f6ecf4aa67f8adea87f12020":
        "55edcddca1a5e9eee4c199304abc44543eb31ef3c74d2e97253ae6b659279e97",
    "639f284cf9f71b130dd2aa6611aabad5f859186a65caa866f410f707a0633617":
        "6b0153230c7ca007480dcc4d14796b4b91dd423407ca803b51b3ddae406bccf3",
    "7edc1b80695297d2684aa17340f0392be51cf682490b1e239190a8d6eaad0d88":
        "f7683ac209502ea72130a1e56a7a24700710b9981e099956f4b375cf9f244ce3",
    "5544b129c87799f4967c6a61997b92f6123e7910e3c1ea5ab0a04ffc82c7565d":
        "5ae8501a0f5187743c478bc17fd7c55d9042165a34a8c1b20a60ae67db04eef2",
}


def completion_source_digest(current):
    return _EQUIVALENT_SOURCE_DIGESTS.get(current, current)


def _completion_receipt(output, key):
    folder = output/'.distill-completed'
    receipt = folder/f'{key}.json'
    if folder.resolve() != folder or receipt.is_symlink():
        raise ValueError('invalid distillation completion path')
    return receipt


def _completion_info_digest(output):
    path = output/'meta/info.json'
    local = _on_local_ntfs(output)
    saved = None

    def read():
        nonlocal saved
        checked = _path(output, 'meta/info.json')
        stamp = archive_stamp(checked) if local else None
        if stamp is not None and saved is not None and saved[0] == stamp:
            return saved[1]
        checksum = digest(checked)
        saved = ((stamp, checksum) if stamp is not None and archive_stamp(path) == stamp else None)
        return checksum

    return read


def _completed_window(output, key, cached_digest, *, marker_catalog=None, info_digest=None):
    receipt = _completion_receipt(output, key)
    if not receipt.is_file():
        return False
    try:
        envelope = json.loads(receipt.read_bytes())
        record = envelope['record']
        if envelope['sha256'] != _receipt_checksum(record) or record['key'] != key:
            raise ValueError('invalid completion checksum')
        eid = validate_episode_id(record['episode'])
        marker_path = f'meta/episodes/{eid}.parquet'
        checked_marker = _path(output, marker_path)
        if not checked_marker.exists():
            return False  # The attempted copy never reached marker publication.
        marker, marker_hash = (marker_catalog.read_with_digest(checked_marker) if marker_catalog is not None
                               else _read_staging_marker(checked_marker))
        files = record['files']
        required = _required_episode_assets(eid)
        assets = json.loads(marker['assets_json'])
        if (set(files) != required | {marker_path, f'goals/{eid}.parquet', f'teacher/{eid}.jsonl'}
                or set(assets) != required or any(files[name] != assets[name] for name in required)
                or files[marker_path] != marker_hash
                or (digest(_path(output, 'meta/info.json')) if info_digest is None else info_digest())
                != record['dataset_sha256']):
            raise ValueError('completion manifest mismatch')
        for name in required | {f'goals/{eid}.parquet', f'teacher/{eid}.jsonl'}:
            if replay_sidecar_digest(_path(output, name), output, cached=cached_digest) != files[name]:
                raise ValueError('completion asset checksum mismatch')
    except (KeyError, OSError, TypeError, ValueError) as exc:
        raise ValueError('invalid or damaged completed distillation window') from exc
    return True
