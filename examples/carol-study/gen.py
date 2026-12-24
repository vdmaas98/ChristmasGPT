import torch,time
from transformers import BartConfig,BartForConditionalGeneration,BartTokenizerFast
torch.set_num_threads(4)
torch.manual_seed(42)
m=BartForConditionalGeneration(BartConfig.from_pretrained('model'))
m.load_state_dict(torch.load('model/pytorch_model.bin',weights_only=True,map_location='cpu'))
m.eval()
print(sum(p.numel() for p in m.parameters()))
tok=BartTokenizerFast.from_pretrained('model')
prompt='This is a gentle traditional English Christmas carol in G major in 3/4 time, sung on a snowy winter night.'
start=time.time()
with torch.inference_mode():
 for i in range(2):
  batch=m.generate(tok(prompt,return_tensors='pt').input_ids,do_sample=True,top_p=.9,top_k=0,num_beams=1,num_return_sequences=4,max_new_tokens=384,early_stopping=False)
  for j,seq in enumerate(batch):
   abc='X:1\n'+tok.decode(seq,skip_special_tokens=True)
   print(i*4+j,len(abc),abc[:66])
   open(str(i*4+j)+'.abc','w').write(abc)
  print(time.time()-start)
