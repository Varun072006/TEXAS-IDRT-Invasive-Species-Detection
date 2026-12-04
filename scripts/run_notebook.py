"""Execute the notebook in place, saving after every cell."""
import sys, time
import nbformat
from nbclient import NotebookClient

path = sys.argv[1]
nb = nbformat.read(path, as_version=4)
client = NotebookClient(nb, timeout=None, kernel_name="python3", resources={"metadata": {"path": str(__import__("pathlib").Path(path).parent)}})
with client.setup_kernel():
    for i, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        t = time.time()
        try:
            client.execute_cell(cell, i)
        finally:
            nbformat.write(nb, path)
        txt = "".join(o.get("text", "") for o in cell.outputs if o.get("name") == "stdout")
        print(f"=== cell {i} done in {time.time()-t:.0f}s\n{txt[-1200:]}", flush=True)
print("NOTEBOOK COMPLETE", flush=True)
