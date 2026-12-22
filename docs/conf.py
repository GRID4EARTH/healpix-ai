# Configuration file for the Sphinx documentation builder (same setup as healpix-analyse).
import re

REPO = "https://github.com/GRID4EARTH/healpix-ai"

# The pages are also read on GitHub, where a relative link to a source file works.  In the site such
# a file does not exist, so the link is sent to the repository.  hpx-unet has its own page.
_OUTSIDE = re.compile(r"\]\((?:\.\./)+((?:healpix_ai|rust|papers|configs|scripts)/[^)\s]*)\)")


def _link(m):
    if m.group(1) == "rust/hpx-unet/README.md":
        return "](/hpx_unet.md)"
    return f"]({REPO}/blob/main/{m.group(1)})"


def _links_to_repository(app, docname, source):
    if not docname.startswith("autoapi"):
        source[0] = _OUTSIDE.sub(_link, source[0])


def setup(app):
    from pygments.lexers.javascript import JavascriptLexer
    app.add_lexer("jsonc", JavascriptLexer)      # JSON with comments, in the README of hpx-unet
    app.connect("source-read", _links_to_repository)


# ---------------------------------------------------------------------------
# Project information
# ---------------------------------------------------------------------------
project = "healpix-ai"
year = "2026"
author = "Jean-Marc Delouis"
copyright = f"{year}, {author}"
release = "0.0.1"
root_doc = "index"

extensions = [
    "autoapi.extension",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx_design",
    "myst_nb",
]

# ---------------------------------------------------------------------------
# MyST
# ---------------------------------------------------------------------------
myst_enable_extensions = ["amsmath", "colon_fence", "dollarmath", "deflist"]
myst_heading_anchors = 4
nb_execution_mode = "off"

# ---------------------------------------------------------------------------
# API reference, read from the source code: the package is not imported
# ---------------------------------------------------------------------------
autoapi_dirs = ["../healpix_ai"]
autoapi_type = "python"
autoapi_output_dir = "autoapi"
autoapi_options = ["members", "undoc-members", "show-inheritance", "show-module-summary"]
autoapi_keep_files = True
autoapi_add_toctree_entry = False       # listed by api/index.md

suppress_warnings = ["autoapi.python_import_resolution", "ref.python", "intersphinx.external"]

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "torch": ("https://docs.pytorch.org/docs/stable", None),
}

# ---------------------------------------------------------------------------
# HTML: PyData theme
# ---------------------------------------------------------------------------
html_theme = "pydata_sphinx_theme"
html_title = "healpix-ai"
html_theme_options = {
    "navigation_depth": 4,
    "show_toc_level": 2,
    "github_url": REPO,
    "icon_links_label": "Quick Links",
    "navbar_end": ["theme-switcher", "navbar-icon-links"],
    "footer_start": ["copyright"],
}

exclude_patterns = ["_build"]
source_suffix = {".md": "myst-nb", ".ipynb": "myst-nb", ".rst": "restructuredtext"}
