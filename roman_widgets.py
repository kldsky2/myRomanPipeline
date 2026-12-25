"""Optional Notebook-only adapters. Use trusted official helper directories.

These integrations run code, not just read data. Do not point at untrusted
scripts or pickle files. The returned objects require an active Jupyter kernel.
"""
from pathlib import Path
from contextlib import contextmanager
import os
import sys
from roman_planning import support


@contextmanager
def _folder(path):
    old=Path.cwd()
    try:
        os.chdir(path)
        yield
    finally:
        os.chdir(old)


def open_tool(name, folder, *, allow_network=False):
    """Use inside Nexus. A new kernel per tool avoids upstream module conflicts."""
    root=Path(folder).resolve(strict=True)
    if name not in ('guiding','visibility','rist','background'):raise ValueError('Unknown tool')
    if not allow_network:raise ValueError('Interactive helpers can use remote data or a server; opt in explicitly')
    from IPython.display import display
    with _folder(root):
        if name=='visibility':
            return support(root/'rtvt_standalone.py','rtvt_standalone.py').launch_interactive_sky_gantt_with_controls()
        from bokeh.io import output_notebook, show
        output_notebook()
        if name=='guiding':
            dashboard=support(root/'guiding_tool.py','guiding_tool.py').create_dashboard()
            display(dashboard)
            return dashboard
        if name=='rist':
            if not (root/'grid_wfi.pkl').is_file():raise FileNotFoundError('Missing trusted official grid_wfi.pkl')
            return support(root/'plot_rist.py','plot_rist.py')
        from bokeh.application import Application
        from bokeh.application.handlers.function import FunctionHandler
        if 'rbt' in sys.modules:raise RuntimeError('Use a fresh kernel to avoid mixing RBT implementations')
        sys.modules['rbt']=support(root/'rbt.py','rbt.py')
        helper=support(root/'rbvt.py','rbvt.py')
        return show(Application(FunctionHandler(helper.plot_rbt)))
