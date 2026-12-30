"""CLI for the load-dependent version. Evaluation never calls train."""
import argparse
from pathlib import Path
from adapters.merit import DEFAULT
from experiments.merit_loaded import train
from experiments.merit_load_report import report

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--data',type=Path,default=DEFAULT)
    parser.add_argument('--test',action='store_true',help='Score an already frozen selection')
    parser.add_argument('--external',type=Path,help='Optional original TUD01 folder for mass transfer after fitting')
    parser.add_argument('--population',type=int,default=64)
    parser.add_argument('--steps',type=int,default=80)
    parser.add_argument('--workers',type=int,default=10)
    a=parser.parse_args()
    if a.test:
        return report(a.data,a.out,a.external)
    if a.external:parser.error('--external only with --test')
    if a.population<4 or a.steps<1 or a.workers<1:parser.error('Invalid training budget')
    train(a.data,a.out,a.population,a.steps,a.workers)

if __name__=='__main__':main()
