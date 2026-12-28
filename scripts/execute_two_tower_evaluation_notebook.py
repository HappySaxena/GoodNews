"""Execute the Phase 3C notebook in-process when kernel sockets are unavailable."""
from pathlib import Path
import contextlib
import io
import nbformat
import matplotlib
matplotlib.use("Agg")

path = Path("notebooks/04_two_tower_evaluation.ipynb")
notebook = nbformat.read(path, as_version=4)
scope = {"__name__": "__main__"}
number = 0
for cell in notebook.cells:
    if cell.cell_type != "code":
        continue
    number += 1
    stream = io.StringIO()
    with contextlib.redirect_stdout(stream):
        exec(compile(cell.source, f"{path}:cell-{number}", "exec"), scope)
    cell.execution_count = number
    cell.outputs = []
    if stream.getvalue():
        cell.outputs.append(nbformat.v4.new_output("stream", name="stdout", text=stream.getvalue()))
nbformat.write(notebook, path)
print(f"Executed {number} notebook code cells in process")
