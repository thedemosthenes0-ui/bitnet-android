# CPU reference (A8 + ternary, fp32): NLL + argmax per position + greedy reference tokens
import torch,json,time,sys
from safetensors import safe_open
from tokenizers import Tokenizer
torch.set_num_threads(16); torch.set_grad_enabled(False)
tok=Tokenizer.from_file('tokenizer.json').compile()
text=("System: You are a helpful assistant.<|eot_id|>User: Explain how rainbows form, and why the sky is blue.<|eot_id|>Assistant: Rainbows form when sunlight enters water droplets in the atmosphere. "
"The light bends as it enters each droplet, reflects off the back, and bends again as it leaves. Because each colour bends by a slightly different angle, the white light is spread into a band of colours. "
"The sky looks blue because air molecules scatter short wavelengths of light much more strongly than long ones, a process called Rayleigh scattering. "
"At sunset the light travels through more air, so most of the blue is removed and the remaining light looks orange and red.<|eot_id|>User: Write a short python function that returns the n-th Fibonacci number.<|eot_id|>Assistant: def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n")
ids=[128000]+tok.encode(text,add_special_tokens=False).ids
f=safe_open('model.safetensors','pt')
def w(n):
    p=f.get_tensor(n+'.weight'); s=f.get_tensor(n+'.weight_scale').float()
    return torch.cat([((p>>(2*i))&3).to(torch.int8)-1 for i in range(4)]).float()*s
g=lambda n:f.get_tensor(n).float()
E=g('model.embed_tokens.weight'); x=E[torch.tensor(ids)]; T=len(ids)
rms=lambda x,w:x*torch.rsqrt((x*x).mean(-1,keepdim=True)+1e-5)*w
def a8(x):
    s=127/x.abs().amax(-1,keepdim=True).clamp(min=1e-5); return (x*s).round().clamp(-128,127)/s
inv=1/(500000.0**(torch.arange(0,128,2)/128)); t=torch.arange(T)[:,None]*inv; cs=torch.cat([t,t],-1).cos(); sn=torch.cat([t,t],-1).sin()
rot=lambda x:torch.cat([-x[...,64:],x[...,:64]],-1); ap=lambda x:x*cs+rot(x)*sn
mask=torch.full((T,T),float('-inf')).triu(1)
mx=0
for l in range(30):
    P=f'model.layers.{l}.'; h=a8(rms(x,g(P+'input_layernorm.weight')))
    q=ap((h@w(P+'self_attn.q_proj').T).view(T,20,128).transpose(0,1)); k=ap((h@w(P+'self_attn.k_proj').T).view(T,5,128).transpose(0,1)).repeat_interleave(4,0); v=(h@w(P+'self_attn.v_proj').T).view(T,5,128).transpose(0,1).repeat_interleave(4,0)
    a=((q@k.transpose(1,2))/128**.5+mask).softmax(-1)@v; a=a.transpose(0,1).reshape(T,2560)
    x=x+a8(rms(a,g(P+'self_attn.attn_sub_norm.weight')))@w(P+'self_attn.o_proj').T
    h=a8(rms(x,g(P+'post_attention_layernorm.weight'))); u=torch.relu(h@w(P+'mlp.gate_proj').T)**2*(h@w(P+'mlp.up_proj').T)
    x=x+a8(rms(u,g(P+'mlp.ffn_sub_norm.weight')))@w(P+'mlp.down_proj').T; mx=max(mx,x.abs().max().item())
lo=(rms(x,g('model.norm.weight'))@E.T).float(); lp=lo.log_softmax(-1)
nll=[-lp[i,ids[i+1]].item() for i in range(T-1)]; am=lo.argmax(-1).tolist()
print('T',T,'mean nll',sum(nll)/len(nll),'max|x|',mx)
json.dump({'ids':ids,'nll':nll,'argmax':am},open('ref.json','w')); print(tok.decode(am[-40:]))
