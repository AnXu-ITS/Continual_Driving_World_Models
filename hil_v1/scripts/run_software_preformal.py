"""Independent small software integration set. Hardware P1/P2/P3 remain separate."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]

def run(out,checkpoint):
    out.mkdir(parents=True,exist_ok=False)
    scenarios=[('normal_N_1','N','none'),('normal_N_2','N','none'),('normal_S','S','none'),
        ('normal_N_return','N_return','none'),('crc','N','crc'),('version','N','version'),
        ('replay','N','replay'),('invalid_value','N','nan'),('delay_250ms','N','delay'),
        ('drop_three_frames','N','drop'),('disconnect','N','disconnect'),('reconnect_new_episode','N','none')]
    manifest=[]
    for index,(name,regime,fault) in enumerate(scenarios):
        args=[sys.executable,'-B',str(ROOT/'scripts/run_loopback.py'),'--out',str(out/name),
              '--checkpoint',str(checkpoint),'--fault',fault,'--regime',regime,'--run-id',str(800201+index)]
        process=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf-8',timeout=35)
        (out/f'{name}.log').write_text(process.stdout+process.stderr,encoding='utf-8')
        manifest.append({'name':name,'regime':regime,'fault':fault,'exit_code':process.returncode,'command':args})
        (out/'executions.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
        print(name,process.returncode,flush=True)
        if process.returncode:raise RuntimeError('Retained failed software integration run')
    (out/'scope.json').write_text(json.dumps({'evidence_level':'HOST_SIMULATION_REAL_UDP',
        'hardware_participation':False,'data_role':'preformal_software','formal_started':False,
        'cannot_satisfy_hardware_P1_P2_P3':True},indent=2),encoding='utf-8')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True)
    a=p.parse_args();run(a.out.resolve(),a.checkpoint.resolve())
