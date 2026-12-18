"""Read-only V19 Pro evaluation using the existing project runtime."""
from pathlib import Path
import argparse,sys
p=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--project',type=Path,default=p.parent)
parser.add_argument('--rack',choices=['center','front10','rear10'],default='center')
a=parser.parse_args()
sys.dont_write_bytecode=True
sys.path.insert(0,str(a.project/'cad_v14'))
from val_pro import run_pro_validation
from policy import PureNumpyOnnxPolicy
onnx=a.project/'runs/v19_balanced_pd_s42/locomotion_v5_cad14_best_95_elu.onnx'
xml=p/('allterrain_pro'+('' if a.rack=='center' else '_'+a.rack)+'.xml')
print(run_pro_validation(PureNumpyOnnxPolicy(onnx),xml,hip_pd=True,verbose=True))
