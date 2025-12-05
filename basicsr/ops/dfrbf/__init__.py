"""Module entry for divergence-free RBF decoders with backend selection."""

import importlib
import logging
from typing import Optional, Tuple, Type

from .dfrbf_pytorch import DFRBFDecoderPyTorch
from .kernels import Poly6, WendlandC2, WendlandC4, kernel_matrix_2d
from .pyramid_decoder import MultiScaleCoeffHead, PyramidDFRBFDecoder

__all__ = [
    'WendlandC4',
    'WendlandC2',
    'Poly6',
    'kernel_matrix_2d',
    'DFRBFDecoderPyTorch',
    'get_dfrbf_decoder',
    'PyramidDFRBFDecoder',
    'MultiScaleCoeffHead',
]

logger = logging.getLogger('basicsr')


def _load_taichi_decoder() -> Tuple[Optional[Type], Optional[str]]:
    """Try to import the Taichi decoder class if available."""
    if importlib.util.find_spec('taichi') is None:
        return None, 'taichi is not installed'

    try:
        module = importlib.import_module('.dfrbf_taichi', __name__)
    except ModuleNotFoundError as exc:
        return None, str(exc)
    except Exception as exc:  # pragma: no cover - defensive guard
        return None, str(exc)

    decoder_cls = getattr(module, 'DFRBFDecoderTaichi', None)
    if decoder_cls is None:
        return None, 'DFRBFDecoderTaichi not found in taichi backend module'
    return decoder_cls, None


def get_dfrbf_decoder(backend: str = 'auto', **kwargs):
    """Factory for divergence-free RBF decoders.

    Args:
        backend: One of ``'auto'``, ``'taichi'`` or ``'pytorch'``.
        **kwargs: Passed to the selected backend decoder constructor.
    """
    backend_key = backend.lower()

    if backend_key == 'auto':
        decoder_cls, err = _load_taichi_decoder()
        if decoder_cls is not None:
            logger.info('DFRBF decoder backend: taichi')
            return decoder_cls(**kwargs)

        reason = f' (reason: {err})' if err else ''
        logger.info('DFRBF decoder backend: pytorch%s', reason)
        return DFRBFDecoderPyTorch(**kwargs)

    if backend_key == 'taichi':
        decoder_cls, err = _load_taichi_decoder()
        if decoder_cls is None:
            raise ImportError(f'Taichi backend requested but unavailable: {err}')

        logger.info('DFRBF decoder backend: taichi')
        return decoder_cls(**kwargs)

    if backend_key == 'pytorch':
        logger.info('DFRBF decoder backend: pytorch')
        return DFRBFDecoderPyTorch(**kwargs)

    raise ValueError(f'Unsupported backend "{backend}". Choose from "auto", "taichi", or "pytorch".')
