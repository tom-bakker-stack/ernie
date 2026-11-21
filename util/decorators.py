import inspect
from collections.abc import Callable
from functools import wraps

def config_parse[**P, R](fn: Callable[P, R]) -> Callable[P, R]:
    """Drop keyword arguments that ``fn`` does not accept.

    Lets one shared config be unpacked into many functions, each taking only
    its own keys. A keyword is dropped when ``fn`` has no parameter of that
    name (unless ``fn`` takes ``**kwargs``), or when a positional argument
    already fills it.

    Parameters
    ----------
    fn : Callable[P, R]
        Function to wrap.

    Returns
    -------
    Callable[P, R]
        Wrapped function with the same signature and docstring.

    Notes
    -----
    Misspelled keywords are dropped silently, e.g. ``bais=1.0`` for ``b``.

    Examples
    --------
    >>> @config_parse
    ... def add(x, y=0):
    ...     return x + y
    >>> add(1, y=2, z=3)
    3
    >>> add(1, 5, y=2)
    6
    """
    # Function signature required for mapping args and kwargs to function
    sig = inspect.signature(fn)
    # Extracting input parameters
    vars = set(sig.parameters)
    # Function allows kwargs
    has_kw = any(p.kind is p.VAR_KEYWORD for p in sig.parameters.values())
    @wraps(fn)
    def wrapper(*args, **kw):
        # Occupied variables
        occ = sig.bind_partial(*args).arguments
        # Building function from valid parameters
        return fn(
            *args,
            **{k: v for k, v in kw.items()
               # for the kw arguments filter based on occupied vars and 
               # wheter function allows for kwargs
                if k not in occ and (has_kw or k in vars)
            }
        )
    return wrapper 




