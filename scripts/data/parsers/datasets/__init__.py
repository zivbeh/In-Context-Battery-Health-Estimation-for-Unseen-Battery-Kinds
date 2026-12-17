"""One parser module per dataset.

Every parser exposes the same two functions:

    list_cells(raw_dir) -> list of cell ids
    load_cell(raw_dir, cell_id) -> parsers.standardize.Cell

Add a new dataset by writing such a module and listing it in PARSERS.
"""

from . import cmu, kit, nasa, stanford_nca

PARSERS = {
    "cmu": cmu,
    "kit": kit,
    "nasa": nasa,
    "stanford_nca": stanford_nca,
}
