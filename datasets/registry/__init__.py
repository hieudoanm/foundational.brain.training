"""Dataset registry: schema, loader, validation."""

from .loader import RegistryError, iter_datasets, load_registry, registry_path

__all__ = ["RegistryError", "iter_datasets", "load_registry", "registry_path"]
