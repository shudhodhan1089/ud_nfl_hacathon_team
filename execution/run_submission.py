"""Execute the notebook in process with IPython, preserving rich displays."""
from pathlib import Path
import contextlib, io, sys, base64
import nbformat as nb
from IPython.utils.capture import capture_output
from IPython.core.interactiveshell import InteractiveShell

path = Path("submission/final_analysis.ipynb")
book = nb.v4.new_notebook(metadata={"kernelspec":dict(name="python3",language="python",display_name="Python 3")})
shell = InteractiveShell.instance()
counter = 0

def run(s):
    global counter
    if s.startswith("#"):
        book.cells.append(nb.v4.new_markdown_cell(s))
        return
    counter += 1
    print(counter,flush=True)
    c = nb.v4.new_code_cell(s,execution_count=counter)
    with capture_output() as output:
        result = shell.run_cell(s,store_history=False)
    result.raise_error()
    if output.stdout:
        c.outputs.append(nb.v4.new_output("stream",name="stdout",text=output.stdout))
        print(output.stdout[:170],flush=True)
    if output.stderr:
        print(output.stderr[:500])
    for o in output.outputs:
        data = dict(o.data)
        for k,v in data.items():
            if isinstance(v,bytes):
                data[k] = base64.b64encode(v).decode()
        c.outputs.append(nb.v4.new_output("display_data",data=data,metadata=o.metadata))
    book.cells.append(c)

if "--run" in sys.argv:
    for c in nb.read(path,4).cells:
        run(c.source)
else:
    from execution.build_submission import cells
    for s in cells:
        run(s)
    for s in Path("execution/submission_panels.txt").read_text(encoding="utf-8-sig").split("# %%"):
        if s.strip():
            run(s.strip())
nb.validate(book)
assert counter==8 and len(book.cells[-1].outputs)==8
if Path("artifacts/eda/feature_reliability.csv").exists():
    import pandas as pd
    import numpy as np
    env = shell.user_ns
    tables = Path("artifacts/summaries")
    for key,file in [("assoc","statistical_results"),("results","route_specific_results")]:
        pd.testing.assert_frame_equal(env[key],pd.read_csv(tables/(file+".csv")),atol=1e-9)
    a = pd.read_csv("artifacts/eda/feature_reliability.csv").query("cohort=='all_wr'").set_index("feature")
    np.testing.assert_allclose(env["rel"],a.loc[[k+"_median" for k in env["features"]],["icc_a1","ci_low","ci_high"]],atol=1e-8)
    d = pd.read_csv(tables/"translation_players.csv",index_col=0)
    for col in ["p90","ratio","combine","traditional","combined"]:
        np.testing.assert_allclose(env["d"][col],d[col],atol=1e-9)
    saved = pd.read_csv(tables/"robustness_results.csv").query("scenario=='primary'")
    pd.testing.assert_frame_equal(pd.DataFrame(env["comparisons"]),saved,check_dtype=False,atol=1e-9)
    print("Notebook results match archived estimates, intervals and adjustments.")
nb.write(book,path)
