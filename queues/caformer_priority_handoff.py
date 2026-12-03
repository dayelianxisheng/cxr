"""Finish the active joint experiment, run CAFormer next, then resume preprocessing."""
import os,signal,subprocess,time
from pathlib import Path
base=Path('/home/hzq/resource/outputs')
queue_pid=362469
active_pid=367574
command=Path(f'/proc/{queue_pid}/cmdline').read_bytes()
assert b'convnext_preprocess_20261203.sh' in command
assert b'00_pad448_cross_view' in Path(f'/proc/{active_pid}/cmdline').read_bytes()
os.kill(queue_pid,signal.SIGSTOP)
print('PAUSED queue parent only; active joint training continues',flush=True)
run=base/'cxr-preprocess-20261203/train/17_convnext_preprocess/00_pad448_cross_view/00_pad448_cross_view'
while not (run/'completed.json').exists():
 state=Path(f'/proc/{active_pid}/stat')
 if not state.exists() or state.read_text().split(')')[1].split()[0]=='Z':
  os.kill(queue_pid,signal.SIGCONT)
  raise RuntimeError('Active experiment stopped without completion; restored parent for diagnosis')
 time.sleep(10)
# Stop only the finished queue session so its flock descriptors are released.
while True:
 state=Path(f'/proc/{active_pid}/stat')
 if not state.exists() or state.read_text().split(')')[1].split()[0]=='Z':break
 time.sleep(2)
subprocess.run(['tmux','-L','cxr','kill-session','-t','preprocess_after_methods'],check=True)
print('Joint experiment completed; released queue lock for waiting CAFormer',flush=True)
complete=base/'cxr-caformer-reference-ema-20261203/runs/caformer_s36_seed42_full/COMPLETE.json'
while not complete.exists():
 alive=subprocess.run(['tmux','-L','cxr','has-session','-t','caformer_reference_ema'],capture_output=True)
 if alive.returncode:raise RuntimeError('CAFormer exited before completion; inspect its canonical log')
 time.sleep(15)
subprocess.run(['tmux','-L','cxr','new-session','-d','-s','preprocess_after_methods','bash /home/hzq/resource/code/Competition/official/cls/cxr/queues/convnext_preprocess_20261203.sh'],check=True)
print('CAFormer completed; restored preprocessing queue, completed runs will be skipped',flush=True)
