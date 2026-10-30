"""
SwanLab logging wrapper: centralizes init/log/finish and supports minimal mode.
- When use_swanlab=False, all functions no-op.
- When swanlab_minimal=True, only log key scalars (no images, no verbose training dynamics).
"""

try:
    import swanlab
    SWANLAB_AVAILABLE = True
except ImportError:
    SWANLAB_AVAILABLE = False
    swanlab = None


def init(use_swanlab, project, run_name, config=None):
    """Initialize SwanLab run. No-op if use_swanlab is False or swanlab not installed."""
    if not use_swanlab or not SWANLAB_AVAILABLE:
        return
    swanlab.init(project=project, config=config or {}, name=run_name, reinit=True)


def log_dict(data, step=None, minimal=False, enabled=True):
    """
    Log a dict that may contain swanlab.Image values.
    - enabled: if False, no-op (use_swanlab off).
    - minimal: if True, only log scalar (int/float) values; skip images.
    """
    if not enabled or not SWANLAB_AVAILABLE or data is None:
        return
    try:
        if minimal:
            scalars = {k: v for k, v in data.items() if isinstance(v, (int, float))}
            if scalars:
                if step is not None:
                    swanlab.log(scalars, step=step)
                else:
                    swanlab.log(scalars)
        else:
            if step is not None:
                swanlab.log(data, step=step)
            else:
                swanlab.log(data)
    except Exception:
        pass


def finish(use_swanlab):
    """Finish SwanLab run. No-op if use_swanlab is False."""
    if not use_swanlab or not SWANLAB_AVAILABLE:
        return
    try:
        swanlab.finish()
    except Exception:
        pass
