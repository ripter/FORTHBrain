"""Descriptive comparison only; not a significance test."""
import csv
from pathlib import Path

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"001-dot-product"

def load(path):
    with path.open() as f:
        return {(r["candidate"],r["condition"],r["n"]):r for r in csv.DictReader(f)}

def compare(a,b,output):
    old=load(a); new=load(b)
    with (HERE/output).open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["candidate","condition","n","old_median_ns","new_median_ns",
                    "new_over_old_latency","change_percent","old_iqr_ns","new_iqr_ns",
                    "descriptive_flag"])
        for key in sorted(old.keys() & new.keys(),key=lambda k:(int(k[2]),k[1],k[0])):
            p=old[key];q=new[key]
            x=float(p["median_ns"]);y=float(q["median_ns"])
            px=float(p["iqr_ns"]);qy=float(q["iqr_ns"])
            delta=100*(y/x-1)
            flag="review" if abs(y-x)>max(.05*x,2*(px+qy)) else "within-screen"
            w.writerow([*key,x,y,y/x,delta,px,qy,flag])

compare(OLD/"summary-results.csv",HERE/"summary-results.csv","comparison.csv")
compare(HERE/"summary-results.csv",HERE/"pinned-summary-results.csv",
        "pinned-comparison.csv")
