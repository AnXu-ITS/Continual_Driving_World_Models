# Near-field construction check

`160-nearfield-construction-check.py` printed its result to the terminal and did not write a JSON artefact. Rather than fabricate one, the recorded result is repeated here verbatim from the development log (`03_E5_v2_Development/Development_Log/E5-v2-DEVELOPMENT-LOG.md`, section 9.2):

```
P1 archived N unaffected : the historical gap rule is in force
P1 archived S unaffected : the historical gap rule is in force
P2 declared lead gap (8.0, 24.0) m, shared by BOTH mechanisms
   N: mean=16.067 sd=4.723
   S: mean=16.067 sd=4.723
   identical gap sequence across mechanisms: True
   minimum same-lane clearance: 3.061 m
   any overlapping vehicle pair: False
   smallest direct-leader gap: 8.1 m  (above the 8.0 m contract threshold)
VERDICT: PASS
```

The script is included at `05_Source_Code/Analysis_Scripts/160-nearfield-construction-check.py` and can be re-run, but it requires SUMO and therefore cannot run offline.
