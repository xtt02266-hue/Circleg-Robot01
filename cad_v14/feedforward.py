"""Compare static gravity estimate with the V9 controller. Does not change defaults."""
from bench import *
import env as control
def test(ff):
    control.HIP_GRAV_FF=ff
    e,pi=start()
    rows=[]
    for task,v,x in [('lift',0.,.2),('show',.8,.2),('stairs',.4,.2),('stairs',.8,.725)]:
        row=trial((task,v,x,0.),e,pi)
        rows.append(dict(ff=ff,**row))
    e.close()
    return rows
if __name__=='__main__':
    from multiprocessing import Pool
    with Pool(4) as pool:results=pool.map(test,[.55,.7,.8,.9])
    with (here/'feedforward.csv').open('w') as f:
        w=csv.DictWriter(f,list(results[0][0]));w.writeheader()
        for rows in results:w.writerows(rows)
