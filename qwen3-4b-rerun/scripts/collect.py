"""Create a downloadable archive of public evaluation outputs and logs."""
import tarfile,os
with tarfile.open('/content/qwen-thinking-voting.tar.gz','w:gz') as tar:
 if os.path.isdir('/content/qwen-thinking-voting'):tar.add('/content/qwen-thinking-voting',arcname='results')
 if os.path.isfile('/content/infer.log'):tar.add('/content/infer.log',arcname='results/infer.log')
print('/content/qwen-thinking-voting.tar.gz ready')
