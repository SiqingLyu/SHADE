"""Load the installed SHADE projection engine."""
from functools import lru_cache

class ShadowCoreNotInstalled(RuntimeError):
    """The required projection wheel is missing or incompatible."""

@lru_cache(maxsize=1)
def get_projector():
    try:
        import shadow_core
    except ImportError as exc:
        raise ShadowCoreNotInstalled(
            'Install the matching shadow_core-0.2.0 wheel from '
            'https://github.com/SiqingLyu/SHADE/releases/tag/v0.2.0. '
            'See README.md for Python, CUDA, and CuPy requirements.') from exc
    if shadow_core.__version__ != '0.2.0':
        raise ShadowCoreNotInstalled('This wrapper requires shadow_core 0.2.0; upgrade the installed wheel.')
    return shadow_core.project_shadows_graphical

def project_shadows_graphical(*args, **kwargs):
    return get_projector()(*args, **kwargs)
