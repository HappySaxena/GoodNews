"""Execute the Phase 1B notebook without a Jupyter kernel socket."""
from pathlib import Path
import contextlib
import io
import nbformat

path = Path("notebooks/01_eda.ipynb")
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
print(f"Executed {number} notebook code cells in process; charts saved to reports/eda/")
