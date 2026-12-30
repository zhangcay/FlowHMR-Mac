"""Portable character files and preview preferences, independent of the desktop port."""
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
from shutil import rmtree
from tempfile import NamedTemporaryFile, TemporaryDirectory
from threading import Lock
from time import sleep
from uuid import uuid4

from .character_files import MAX_MODEL_BYTES, MAX_TEXTURE_BYTES, MODEL_EXTENSIONS, TEXTURE_EXTENSIONS, texture_parts

_ID = re.compile(r"[0-9a-f]{64}")
_RETIRED = re.compile(r"\.removed-[0-9a-f]{32}")
_LAYER_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,31}")
_MAX_BUNDLE_BYTES = 1 << 30


def _face_spec(value):
    """Validate the optional 2D expression overlay descriptor in character.json."""
    if not isinstance(value, dict) or value.get("type") != "overlay2d":
        raise ValueError("Unsupported face overlay type")
    atlas = value.get("atlas")
    parts = texture_parts(atlas)
    if not parts or Path(atlas).suffix.lower() not in TEXTURE_EXTENSIONS:
        raise ValueError("Invalid face overlay atlas path")
    columns, rows = value.get("columns"), value.get("rows")
    if (type(columns) is not int or type(rows) is not int
            or not 1 <= columns <= 16 or not 1 <= rows <= 16):
        raise ValueError("Invalid face overlay grid")
    cells = columns * rows
    layers = value.get("layers")
    if (not isinstance(layers, list) or not 1 <= len(layers) <= cells
            or any(not isinstance(layer, str) or not _LAYER_NAME.fullmatch(layer) for layer in layers)
            or len(set(layers)) != len(layers)):
        raise ValueError("Invalid face overlay layers")
    skin, mask = value.get("skin"), value.get("mask")
    if (type(skin) is not int or type(mask) is not int or skin == mask
            or not 0 <= skin < cells or not 0 <= mask < cells):
        raise ValueError("Invalid face overlay cells")
    projection = value.get("projection")
    if not isinstance(projection, dict) or projection.get("anchor") != "head":
        raise ValueError("Invalid face overlay projection")
    center = projection.get("center")
    span = projection.get("span")
    if (not isinstance(center, list) or len(center) != 2
            or any(type(v) not in (int, float) or not isfinite(v) or abs(v) > 2 for v in center)
            or type(span) not in (int, float) or not isfinite(span) or not 0.01 <= span <= 2):
        raise ValueError("Invalid face overlay projection")
    return {"type": "overlay2d", "atlas": "/".join(parts), "columns": columns, "rows": rows,
            "layers": layers, "skin": skin, "mask": mask,
            "projection": {"anchor": "head", "center": [float(center[0]), float(center[1])],
                           "span": float(span)}}


def _read_json(path):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (FileNotFoundError, ValueError):
        return {}


def _pose(value):
    def triple(vector, limit):
        if not isinstance(vector, list) or len(vector) != 3:
            return [0, 0, 0]
        return [max(-limit, min(limit, x)) if type(x) in (int, float)
                and (type(x) is int or isfinite(x)) else 0 for x in vector]

    value = value if isinstance(value, dict) else {}
    rotations = value.get("rotations")
    rotations = rotations if isinstance(rotations, dict) else {}
    normalized = {}
    for key in map(str, range(37)):
        angles = triple(rotations.get(key), 180)
        if any(angles):
            normalized[key] = angles
    pose = {"rotations": normalized, "mirror": value.get("mirror") is True,
            "ikMode": "ik" if value.get("ikMode") == "ik" else "fk",
            "rootRotation": triple(value.get("rootRotation"), 180),
            "rootTranslation": triple(value.get("rootTranslation"), 5)}
    for key in ("pmxBaselineVersion", "vrmBaselineVersion"):
        baseline = value.get(key)
        if type(baseline) is int and baseline == 1:
            pose[key] = baseline
    return pose


class CharacterLibrary:
    def __init__(self, root):
        self.root = Path(root)
        self._lock = Lock()
        self._checked_retired = False

    def _entry(self, identifier):
        if not isinstance(identifier, str) or not _ID.fullmatch(identifier):
            return None
        directory = self.root / identifier
        canonical = self.root.resolve() / identifier
        # A manually moved or replaced entry must never grant access outside the library.
        if not directory.is_dir() or directory.resolve() != canonical:
            return None
        manifest_path = directory / "character.json"
        if manifest_path.resolve() != canonical / "character.json":
            return None
        record = _read_json(manifest_path)
        filename = record.get("filename")
        if (not isinstance(filename, str) or texture_parts(filename) != (filename,)
                or Path(filename).suffix.lower() not in MODEL_EXTENSIONS):
            return None
        file = directory / "files" / filename
        if not file.is_file() or file.resolve() != canonical / "files" / filename:
            return None
        name = record.get("name")
        entry = {"id": identifier, "filename": filename, "name": name if isinstance(name, str) and name else filename,
                 "kind": file.suffix[1:].lower()}
        try:
            face = _face_spec(record.get("face")) if "face" in record else None
        except ValueError:
            face = None
        if face is not None:
            atlas = directory.joinpath("files", *texture_parts(face["atlas"]))
            try:
                resolved = atlas.resolve(strict=True)
            except OSError:
                resolved = None
            if (resolved == canonical.joinpath("files", *texture_parts(face["atlas"]))
                    and resolved.is_file() and 0 < resolved.stat().st_size <= MAX_TEXTURE_BYTES):
                entry["face"] = face
        return entry, file

    def open(self, identifier, selections):
        with self._lock:
            entry = self._entry(identifier)
            if entry is None:
                raise FileNotFoundError("Character is not in the library")
            choice = selections.register(str(entry[1].resolve()))
            if "face" in entry[0]:
                choice["face"] = entry[0]["face"]
            return choice

    def save(self, selections, ticket, name, face=None):
        model, textures = selections.bundle(ticket)
        if texture_parts(model.name) != (model.name,):
            raise ValueError("Invalid character filename")
        label = " ".join(name.split())[:200] if isinstance(name, str) else ""
        record = {"filename": model.name, "name": label or model.stem}
        if face is not None:
            face = _face_spec(face)
            if not any(relative == face["atlas"] for relative, _ in textures):
                raise ValueError("Face overlay atlas is missing from the character bundle")
            record["face"] = face
        self.root.mkdir(parents=True, exist_ok=True)
        digest = sha256()
        total = 0
        with TemporaryDirectory(prefix=".import-", dir=self.root) as scratch:
            entry = Path(scratch) / "entry"
            for relative, source, limit in [
                (model.name, model, MAX_MODEL_BYTES),
                *((path, file, MAX_TEXTURE_BYTES) for path, file in sorted(textures)),
            ]:
                parts = texture_parts(relative)
                candidate = model.parent.joinpath(*parts)
                if (not parts or source.resolve(strict=True) != source
                        or candidate.resolve(strict=True) != source or not source.is_relative_to(model.parent)
                        or not source.is_file() or not 0 < source.stat().st_size <= limit):
                    raise ValueError("Character file changed while importing")
                dest = entry.joinpath("files", *parts)
                dest.parent.mkdir(parents=True, exist_ok=True)
                file_digest, size = sha256(), 0
                with source.open("rb") as src, dest.open("xb") as out:
                    while block := src.read(1 << 20):
                        size += len(block)
                        total += len(block)
                        if size > limit or total > _MAX_BUNDLE_BYTES:
                            raise ValueError("Character bundle is too large")
                        out.write(block)
                        file_digest.update(block)
                if size == 0:
                    raise ValueError("Character file changed while importing")
                digest.update(relative.encode("utf-8") + b"\0" + file_digest.digest())
            identifier = digest.hexdigest()
            (entry / "character.json").write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
            with self._lock:
                existing = self._entry(identifier)
                if existing is not None:
                    return existing[0]
                entry.rename(self.root / identifier)
        return {"id": identifier, **record, "kind": model.suffix[1:].lower()}

    @property
    def _preferences(self):
        return self.root / ".preview.json"

    @staticmethod
    def _purge_retired(root, directory):
        # Only unlink an app-owned staging directory inside this library.
        try:
            if (directory.parent != root or not _RETIRED.fullmatch(directory.name)
                    or not directory.is_dir() or directory.resolve(strict=True) != directory):
                return False
            rmtree(directory)
            return True
        except OSError:
            return False

    def remove(self, identifier, selections):
        with self._lock:
            entry = self._entry(identifier)
            if entry is None:
                raise FileNotFoundError("Character is not in the library")
            root = self.root.resolve(strict=True)
            directory = root / identifier
            if directory.resolve(strict=True) != directory:
                raise ValueError("Character directory is outside the library")
            state = _read_json(self._preferences)
            for record in state.get("actors", {}).values():
                if record.get("id") == identifier:
                    record["id"] = None
                record.get("poses", {}).pop(identifier, None)
            defaults = state.get("defaults", {})
            for slot in [slot for slot, value in defaults.items() if value.get("id") == identifier]:
                del defaults[slot]
            state.get("presets", {}).pop(identifier, None)

            # Move this bundle out of the catalog first. Roll back the move if
            # saving the updated assignments fails, before removing any files.
            retired = root / f".removed-{uuid4().hex}"
            if retired.resolve() != retired or retired.exists():
                raise ValueError("Invalid character removal directory")
            directory.rename(retired)
            try:
                self._write(state)
            except BaseException:
                retired.rename(directory)
                raise
            selections.revoke_directory(directory)
            return self._purge_retired(root, retired)

    def snapshot(self, actor_ids):
        models = []
        with self._lock:
            if self.root.is_dir():
                root = self.root.resolve(strict=True)
                for directory in root.iterdir():
                    if _RETIRED.fullmatch(directory.name):
                        if not self._checked_retired:
                            self._purge_retired(root, directory)
                        continue
                    entry = self._entry(directory.name)
                    if entry is not None:
                        models.append(entry[0])
                self._checked_retired = True
            state = _read_json(self._preferences)
        models.sort(key=lambda item: (item["name"].casefold(), item["filename"].casefold(), item["id"]))
        actors = state.get("actors", {})
        return {"models": models, "defaults": state.get("defaults", {}), "presets": state.get("presets", {}),
                "actors": {identifier: actors[identifier] for identifier in actor_ids if identifier in actors}}

    def set_actor(self, actor, slot, identifier, offsets, *, select):
        with self._lock:
            if identifier is not None and self._entry(identifier) is None:
                raise FileNotFoundError("Character is not in the library")
            state = _read_json(self._preferences)
            defaults = state.setdefault("defaults", {})
            actors = state.setdefault("actors", {})
            record = actors.setdefault(actor, {"id": identifier, "poses": {}})
            if not select and record["id"] != identifier:
                return
            record["id"] = identifier
            offsets = _pose(offsets)
            if identifier is not None:
                record["poses"][identifier] = offsets
                if not select:
                    state.setdefault("presets", {})[identifier] = offsets
            if select or defaults.get(slot, {}).get("actor") == actor:
                defaults[slot] = {"actor": actor, "id": identifier, "offsets": offsets}
            self._write(state)

    def update_pose(self, actor, slot, identifier, transform):
        """Atomically patch the selected character without overwriting another selection."""
        with self._lock:
            state = _read_json(self._preferences)
            record = state.get('actors', {}).get(actor)
            if record is None:
                default = state.get('defaults', {}).get(slot, {})
                if default.get('id') == identifier and identifier is not None:
                    record = {'id': identifier, 'poses': {identifier: default.get('offsets', {})}}
                    state.setdefault('actors', {})[actor] = record
            if record is None or record.get('id') != identifier:
                raise ValueError('Selected character changed; query the actor before editing again')
            if self._entry(identifier) is None:
                raise FileNotFoundError('Character is not in the library')
            offsets = _pose(transform(record.get('poses', {}).get(identifier, {})))
            record.setdefault('poses', {})[identifier] = offsets
            state.setdefault('presets', {})[identifier] = offsets
            if state.get('defaults', {}).get(slot, {}).get('actor') == actor:
                state['defaults'][slot] = {'actor': actor, 'id': identifier, 'offsets': offsets}
            self._write(state)
            return offsets

    def forget_actors(self, ids):
        if not ids:
            return
        with self._lock:
            state = _read_json(self._preferences)
            actors = state.get("actors", {})
            removed = any(identifier in actors for identifier in ids)
            if removed:
                for identifier in ids:
                    actors.pop(identifier, None)
                self._write(state)

    def _write(self, state):
        self.root.mkdir(parents=True, exist_ok=True)
        stream = NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.root, prefix=".preview-",
                                    suffix=".tmp", delete=False)
        path = Path(stream.name)
        try:
            with stream:
                json.dump(state, stream, ensure_ascii=False, separators=(",", ":"))
            for delay in (0.01, 0.025, 0.05, 0.1, 0.2, None):
                try:
                    path.replace(self._preferences)
                    break
                except PermissionError as error:
                    # Windows readers can momentarily block an atomic replace.
                    if delay is None or getattr(error, "winerror", None) not in (5, 32, 33):
                        raise
                    sleep(delay)
        finally:
            path.unlink(missing_ok=True)
