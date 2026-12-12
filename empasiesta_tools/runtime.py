"""Notebook resources and widget adapters for the supported AiiDAlab runtime."""

from importlib.resources import files

import yaml


def read_protocols():
    """Load immutable defaults packaged with the app, independently of its path."""
    return yaml.safe_load(
        files("empasiesta_tools")
        .joinpath("protocols/protocols_defaults.yaml")
        .read_text()
    )


def uploaded_files(value):
    """Yield filename/bytes pairs from ipywidgets 8 FileUpload records."""
    for record in value:
        yield record["name"], bytes(record["content"])


def example_structure_path(filename):
    """Return the packaged example, independently of the app checkout name."""
    return str(files("empasiesta_tools").joinpath("example_structures", filename))


def expand_outputs():
    """Keep notebook and widget output in the ordinary page flow."""
    from IPython.display import HTML, display

    display(
        HTML("""<style>
    .output_scroll, .output_subarea, .jp-OutputArea-output,
    .jupyter-widgets-output-area .output_area {
        max-height: none !important;
    }
    .output_scroll, .jp-OutputArea.jp-mod-scrollable {
        height: auto !important; overflow: visible !important;
    }
    </style>""")
    )
