import subprocess,sys,os
os.makedirs('/content/qwen-small-voting',exist_ok=True)
f=open('/content/qwen-small-voting/setup.log','a')
p=subprocess.Popen([sys.executable,'-m','pip','install','-q','vllm','datasets'],stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
print('setup pid',p.pid)
