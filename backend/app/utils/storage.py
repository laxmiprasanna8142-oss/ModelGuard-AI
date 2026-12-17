import hashlib
import os
from pathlib import Path
import pickle
from typing import Any
import joblib
import joblib.numpy_pickle as npk


class ArtifactSecurityError(ValueError):
    """Raised when a model artifact fails checksum, format, or safe-deserialization checks."""


_ALLOWED_MODULE_PREFIXES = (
    "sklearn.",
    "numpy.",
    "scipy.",
    "pandas.",
    "joblib.numpy_pickle",
)

_ALLOWED_EXACT_MODULES = {
    "numpy",
    "copyreg",
    "copy_reg",
    "joblib.numpy_pickle",
    "app.services.preprocessing_service",
}

_ALLOWED_BUILTINS = {
    "bool",
    "bytearray",
    "bytes",
    "complex",
    "dict",
    "float",
    "frozenset",
    "int",
    "list",
    "object",
    "range",
    "set",
    "slice",
    "str",
    "tuple",
}

_ALLOWED_COLLECTIONS = {
    "OrderedDict",
    "defaultdict",
    "deque",
}

_BLOCKED_MODULE_PREFIXES = (
    "os",
    "posix",
    "nt",
    "subprocess",
    "sys",
    "socket",
    "http",
    "urllib",
    "shutil",
    "ctypes",
    "marshal",
    "types",
    "importlib",
    "pty",
    "commands",
    "operator",
    "webbrowser",
    "tempfile",
    "pathlib",
    "io",
)


def _is_safe_pickle_symbol(module: str, name: str) -> bool:
    """Strictly allowlist deserializable classes to prevent arbitrary pickle code execution."""
    mod = str(module or "")
    sym = str(name or "")
    top_mod = mod.split(".", 1)[0]

    if top_mod in _BLOCKED_MODULE_PREFIXES or mod in _BLOCKED_MODULE_PREFIXES:
        return False

    if mod == "builtins" or mod == "__builtin__":
        return sym in _ALLOWED_BUILTINS

    if mod == "collections":
        return sym in _ALLOWED_COLLECTIONS

    if mod == "_codecs" and sym == "encode":
        return True

    if mod == "app.services.preprocessing_service" and sym == "IQRClipper":
        return True

    if mod in _ALLOWED_EXACT_MODULES:
        return not sym.startswith("__")

    if any(mod.startswith(prefix) for prefix in _ALLOWED_MODULE_PREFIXES):
        # Disallow internal module escape vectors such as getattr/import attributes
        if sym in {"__import__", "eval", "exec", "getattr", "setattr", "open", "system"}:
            return False
        return True

    return False


class SafeJoblibUnpickler(npk.NumpyUnpickler):
    """Restricted Joblib/Numpy unpickler blocking unsafe globals before execution."""

    def find_class(self, module: str, name: str) -> Any:
        if not _is_safe_pickle_symbol(module, name):
            raise ArtifactSecurityError(
                f"Blocked unsafe serialized symbol '{module}.{name}'. "
                "Only trusted Scikit-learn / NumPy / SciPy / Pandas pipeline objects are permitted."
            )
        return super().find_class(module, name)


def compute_file_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8192), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_joblib_bundle(bundle: dict[str, Any], target_path: Path) -> str:
    """Persist a Scikit-learn pipeline bundle via Joblib and return its SHA-256 checksum."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, target_path)
    return compute_file_sha256(target_path)


def safe_load_joblib_bundle(
    artifact_path: Path,
    expected_checksum: str | None = None,
) -> tuple[Any, str]:
    """Verify checksum and deserialize a Joblib model artifact via SafeJoblibUnpickler."""
    if not artifact_path.exists():
        raise FileNotFoundError(f"Model artifact not found: {artifact_path}")

    actual_checksum = compute_file_sha256(artifact_path)
    if expected_checksum and expected_checksum.strip().lower() != actual_checksum.lower():
        raise ArtifactSecurityError(
            "Artifact SHA-256 checksum verification failed: uploaded checksum does not match expected digest."
        )

    filename = os.fspath(artifact_path)
    try:
        with open(filename, "rb") as raw_handle:
            with npk._validate_fileobject_and_memmap(raw_handle, filename, mmap_mode=None) as (
                fobj,
                validated_mmap,
            ):
                if isinstance(fobj, str):
                    raise ArtifactSecurityError(
                        "Legacy unverified Joblib compatibility format (< 0.10) is not permitted."
                    )
                unpickler = SafeJoblibUnpickler(
                    filename,
                    fobj,
                    ensure_native_byte_order=True,
                    mmap_mode=validated_mmap,
                )
                loaded = unpickler.load()
                return loaded, actual_checksum
    except ArtifactSecurityError:
        raise
    except (pickle.UnpicklingError, EOFError, ValueError, RuntimeError, AttributeError, ImportError) as exc:
        raise ArtifactSecurityError(f"Incompatible or corrupted Joblib artifact: {exc}") from exc


def load_joblib_bundle(
    artifact_path: Path,
    expected_checksum: str | None = None,
) -> dict[str, Any]:
    """Safely load a persisted Joblib model bundle."""
    loaded, _ = safe_load_joblib_bundle(artifact_path, expected_checksum=expected_checksum)
    return loaded
