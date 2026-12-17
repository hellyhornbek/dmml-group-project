"""
paths.py - where the exports go.

Every research question has a folder (RQ1 (Hans), RQ2 (Bastian), RQ3 (Esraa), RQ4 (Johan)) with a "Processed Data" folder inside it.
Give your first name and the tables are saved there, so the shared Output folder does not fill up with everyone's files
and each RQ notebook finds its own tables next to it.

    from Scripts.paths import output_folder
    OUTPUT = output_folder("Hans")     # -> "../RQ1 (Hans)/Processed Data"
    OUTPUT = output_folder(None)       # -> "Output" (next to the notebook)
"""

from pathlib import Path


def output_folder(owner, default="Output", base=".."):
    """The Processed Data folder of the research question that has `owner` in brackets in its name.
    `base` is the folder that holds the RQ folders (one level up from the Pre-Processing notebook).
    The folder itself is made by the scripts when they save, only the RQ folder must exist."""
    if owner is None or str(owner).strip() == "":
        return default
    rq_folders = sorted(p for p in Path(base).glob("RQ*") if p.is_dir())
    found = [p for p in rq_folders if f"({str(owner).strip().lower()})" in p.name.lower()]
    if len(found) != 1:
        raise ValueError(f"found {len(found)} research question folders for '{owner}' in {Path(base).resolve()}. "
                         f"The folders are: {', '.join(p.name for p in rq_folders) or 'none'}. "
                         f"Write the name as it is in brackets in the folder name, or set OWNER = None for the Output folder")
    return str(found[0] / "Processed Data")
