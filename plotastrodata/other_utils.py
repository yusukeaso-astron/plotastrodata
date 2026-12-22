from os import PathLike

from plotastrodata import _lazy_types as _types
from plotastrodata._type_utils import PathInput

__all__ = [
    'close_figure',
]


def close_figure(fig: '_types.Figure',
                 savefig: dict | PathInput | None = None,
                 show: bool = False, tight: bool = True) -> None:
    """Save, show, and close the figure.

    If ``savefig`` is provided, the figure is saved with Matplotlib
    ``Figure.savefig``. Existing files with the same name are
    overwritten by Matplotlib. After optional saving/showing, the figure
    is closed with ``plt.close(fig)``.

    Default keyword values:
        Figure.savefig: ``bbox_inches='tight'`` and
        ``transparent=True``. Values in ``savefig`` override these
        defaults.

    Args:
        fig (Figure): Matplotlib figure to save, show, and close.
        savefig (dict, str, or os.PathLike, optional): For ``Figure.savefig``.
            Existing files may be overwritten, and the figure is closed
            after saving/showing. Defaults to None.
        show (bool, optional): True means doing plt.show(). Defaults to
            False.
        tight (bool, optional): True means doing fig.tight_layout().
            Defaults to True.
    """
    import matplotlib.pyplot as plt

    savefig0 = {'bbox_inches': 'tight', 'transparent': True}
    if tight:
        fig.tight_layout()
    if savefig is not None:
        s = ({'fname': savefig} if isinstance(savefig, (str, PathLike))
             else savefig)
        savefig0.update(s)
        fig.savefig(**savefig0)
    if show:
        plt.show()
    plt.close(fig)
