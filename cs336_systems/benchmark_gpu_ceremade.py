import torch 
import torch.nn.functional as F
import timeit
import argparse
from cs336_basics import *
from cs336_basics.model import *
from cs336_basics.data import *
from cs336_basics.nn_utils import *
from cs336_basics.optimizer import *
import numpy as np
import cs336_basics.model
from cs336_basics.tokenizer import *
from tokenizers import Tokenizer
#import nsys
if __name__ == 'main':
    parser=argparse.ArgumentParser()

    #Add all the hyperparameters in Parser mode
    #Training parameters
    parser.add_argument("--lr", default=2e-3,type=float)
    parser.add_argument("--wd", default=5e-3,type=float)
    parser.add_argument("--betas", default=(0.9, 0.999),type=tuple)
    parser.add_argument("--alpha_max", default=1e-3,type=float)
    parser.add_argument("--alpha_min", default=1e-4,type=float)
    parser.add_argument("--t_w",default=500,type=int) # choose 1-10% of the run that is in the warmup phase
    parser.add_argument("--t_c",default=5000,type=int) # choose such that the end of training coincides with the end of decay phases
    parser.add_argument("--max_norm",default=10.0,type=float)
    parser.add_argument("--context_length", default=256,type=int)
    parser.add_argument("--num_layers", default=4,type=int)
    parser.add_argument("--num_heads", default=16,type=int)
    parser.add_argument("--d_model", default=512,type=int)
    parser.add_argument("--d_ff", default=1280,type=int)
    parser.add_argument("--theta", default=10000,type=int)
    parser.add_argument("--vocab_size", default=4096,type=int)
    parser.add_argument('--iterations', default=5005,type=int)
    parser.add_argument('--batch_size', default=32, type=int)
    parser.add_argument('--number_tokens', default=400000000, type=int)
    parser.add_argument('--Device', default='mps')


config_GPT2_small={ 'lr': 2e-3, 'wd': 5e-3, 'betas': (0.9, 0.999), 'alpha_max': 1e-3, 'alpha_min': 1e-4, 't_w': 500, 't_c': 5000, 'max_norm': 10.0, 'context_length': 256, 'num_layers': 12, 'num_heads': 12, 'd_model': 768, 'd_ff': 3072, 'theta': 10000, 'vocab_size': 10000, 'iterations': 5005, 'batch_size': 32, 'number_tokens': 400000000}
config_GPT2_medium={ 'lr': 2e-3, 'wd': 5e-3, 'betas': (0.9, 0.999), 'alpha_max': 1e-3, 'alpha_min': 1e-4, 't_w': 500, 't_c': 5000, 'max_norm': 10.0, 'context_length': 256, 'num_layers': 24, 'num_heads': 16, 'd_model': 1024, 'd_ff': 4096, 'theta': 10000, 'vocab_size': 8192, 'iterations': 5005, 'batch_size': 32, 'number_tokens': 400000000}
config_GPT2_large={ 'lr': 2e-3, 'wd': 5e-3, 'betas': (0.9, 0.999), 'alpha_max': 1e-3, 'alpha_min': 1e-4, 't_w': 500, 't_c': 5000, 'max_norm': 10.0, 'context_length': 256, 'num_layers': 36, 'num_heads': 20, 'd_model': 1280, 'd_ff': 5120, 'theta': 10000, 'vocab_size': 8192, 'iterations': 5005, 'batch_size': 32, 'number_tokens': 400000000}
config_GPT2_xlarge={ 'lr': 2e-3, 'wd': 5e-3, 'betas': (0.9, 0.999), 'alpha_max': 1e-3, 'alpha_min': 1e-4, 't_w': 500, 't_c': 5000, 'max_norm': 10.0, 'context_length': 256, 'num_layers': 32, 'num_heads': 32, 'd_model': 2560, 'd_ff': 10240, 'theta': 10000, 'vocab_size': 8192, 'iterations': 5005, 'batch_size': 32, 'number_tokens': 400000000}
conig_GPT2_10B={ 'lr': 2e-3, 'wd': 5e-3, 'betas': (0.9, 0.999), 'alpha_max': 1e-3, 'alpha_min': 1e-4, 't_w': 500, 't_c': 5000, 'max_norm': 10.0, 'context_length': 256, 'num_layers': 50, 'num_heads': 36, 'd_model': 4608, 'd_ff': 12288, 'theta': 10000, 'vocab_size': 8192, 'iterations': 5005, 'batch_size' : 32, 'number_tokens': 400000000}


def benchmarking_script(config, w, n, mode,device=None):
    d_model=config['d_model']
    d_ff=config['d_ff']
    vocab_size=config['vocab_size']
    num_layers=config['num_layers']
    num_heads=config['num_heads']
    rope_theta=config['theta']
    context_length=config['context_length']
    batch_size=config['batch_size']
    lr= config['lr']
    betas=config['betas']
    wd=config['wd']
    max_norm=config['max_norm']
    #Load right Device
    if torch.cuda.is_available():
        Device= torch.device("cuda")
    else:    
        Device = torch.device("cpu")
    print("Using:", Device)
    #dvocab=4096
    cs336_basics.model.scaled_dot_product_attention = scaled_dot_product_attention_annotated
    cs336_basics.model.CausalMultiHeadSelfAttention = CausalMultiHeadSelfAttention_annotated
    cs336_basics.model.BasicsTransformerBlock = TransformerBlock_annotated

    model=BasicsTransformerLM(vocab_size,context_length,d_model,num_layers,num_heads,d_ff,rope_theta)
    
    model.to(Device)
    # Load data 
    with open('cs336-basics/data/fineweb_100k/tokenizer.json','r', encoding="utf-8") as f:
        obj=json.load(f)
    #    print(obj.keys())
    #    print(obj['pre_tokenizer'])
    #    add_tokens=['<eos>','<unk>']
    #    vocab=dict()
        #print(obj["model"]["vocab"])
        #print(len(obj["model"]["vocab"]))
        #for (i,j) in enumerate(obj["model"]["vocab"]):
        #    vocab[i]=j.encode('utf8')
    #    merges=[(h.encode('utf8'),g.encode('utf8')) for [h,g] in obj["model"]["merges"]]
    #    tokeniker=BPETokenizer(vocab,merges,['<eos>','<unk>'])
    #training_tokenized_mm=np.load('cs336-basics/data/fineweb_100k/train.bin',mmap_mode='r',)
    tokenizer=Tokenizer.from_file('cs336-basics/data/fineweb_100k/tokenizer.json')
    training_tokenized_mm=np.random.randint(0,vocab_size,(100000))
    # Préparer un batch AVANT de commencer le chronométrage.
    inputs, targets = get_batch(
        training_tokenized_mm,
        batch_size,
        context_length,
        str(Device),
    )

    # Créer UN optimiseur, réutilisé pendant toutes les étapes.
    optimizer = AdamW(
        model.parameters(),
        lr=lr,
        betas=betas,
        weight_decay=wd,
    )
    model.train()

    if mode not in ("forward", "forward_backward", "training"):
        raise ValueError(f"Mode inconnu : {mode}")
    
    # Cette fonction effectue exactement UNE étape.
    def one_step():

        if mode == "forward":
            # Une seule passe, sans construire le graphe des gradients.
            with torch.no_grad():
                #with torch.autocast(device_type="cuda", dtype=torch.float16):
                #    model(inputs)
                model(inputs)
        else:
            # Effacer les gradients de l'étape précédente.
            optimizer.zero_grad()

            # Forward : calculer les prédictions et la loss.
            #with torch.autocast(device_type="cuda", dtype=torch.float16):
            predictions = model(inputs)
            loss = cross_entropy(predictions, targets)

            # Backward : calculer les gradients.
            loss.backward()

            # En mode training, mettre aussi les paramètres à jour.
            if mode == "training":
                clip_gradient(model.parameters(), max_norm)
                optimizer.step()

        # Attendre que le GPU ait terminé cette étape.
        torch.cuda.synchronize()

    # Terminer les opérations CUDA de préparation.
    for i in range(w):
        one_step()


    torch.cuda.synchronize()
    torch.cuda.memory._record_memory_history(max_entries=1000000)
    # Mesure : timeit appelle one_step exactement n fois.
    L=[]
    for i in range(n):
        L.append(timeit.timeit(one_step, number=1))
    #total_seconds = timeit.timeit(one_step, number=n)
    total_seconds=sum(L)
    # Renvoyer le temps moyen d'une étape.
    average_seconds = total_seconds / n
    Var=[(x-average_seconds)**2 for x in L]
    variance=sum(Var)

    torch.cuda.memory._dump_snapshot('memory_snapshot.pickle')
    torch.cuda.memory._record_memory_history(enabled=None)
    
    return average_seconds,variance


def mixed_precision_benchmarking_script():
    s = torch.tensor(0,dtype=torch.float32)
    for i in range(1000):
        s += torch.tensor(0.01,dtype=torch.float32)
    print(s)
    s = torch.tensor(0,dtype=torch.float16)
    for i in range(1000):
        s += torch.tensor(0.01,dtype=torch.float16)
    print(s)
    s = torch.tensor(0,dtype=torch.float32)
    for i in range(1000):
        s += torch.tensor(0.01,dtype=torch.float16)
    print(s)
    s = torch.tensor(0,dtype=torch.float32)
    for i in range(1000):
        x = torch.tensor(0.01,dtype=torch.float16)
        s += x.type(torch.float32)
    print(s)
    return()

class small_NN(nn.Module):
    def __init__(self, in_features, out_features,dtype=torch.bfloat16):
        super().__init__()
        self.fc1 = nn.Linear(in_features, 10, bias=False,dtype=dtype)
        self.ln = nn.LayerNorm(10, dtype=dtype)
        self.fc2 = nn.Linear(10, out_features, bias=False,dtype=dtype)
        self.relu = nn.ReLU()
    def forward(self, x):
        x = self.relu(self.fc1(x))
        print(f'after linear1 dtype{x.dtype}')
        x = self.ln(x)
        print(f'after layernorm dtype{x.dtype}')
        z = self.fc2(x)
        print(f'after linear2 dtype{z.dtype}')
        return z


model=small_NN(100, 10).to("cuda")
dtype=torch.float16
x=torch.randn(32, 100, device="cuda", dtype=dtype)
with torch.autocast(device_type="cuda", dtype=dtype):
    y = model(x)
    print(f'input dtype{x.dtype}')
    print(f'linear1 dtype{model.fc1.weight.dtype}')
    print(f'layer dtype{model.ln.weight.dtype}')
    print(f'linear2 dtype{model.fc2.weight.dtype}')
    print(f'output dtype{y.dtype}')
    loss=F.mse_loss(y, torch.randn(32, 10, device="cuda", dtype=dtype))
    print(f'loss dtype{loss.dtype}')
    loss.backward()
    print(f'linear1 grad dtype{model.fc1.weight.grad.dtype}')
    print(f'linear2 grad dtype{model.fc2.weight.grad.dtype}')

mixed_precision_benchmarking_script()

model=small_NN(100, 10).to("cuda")
dtype=torch.bfloat16
x=torch.randn(32, 100, device="cuda", dtype=dtype)
with torch.autocast(device_type="cuda", dtype=dtype):
    y = model(x)
    print(f'input dtype{x.dtype}')
    print(f'linear1 dtype{model.fc1.weight.dtype}')
    print(f'layer dtype{model.ln.weight.dtype}')
    print(f'linear2 dtype{model.fc2.weight.dtype}')
    print(f'output dtype{y.dtype}')
    loss=F.mse_loss(y, torch.randn(32, 10, device="cuda", dtype=dtype))
    print(f'loss dtype{loss.dtype}')
    loss.backward()
    print(f'linear1 grad dtype{model.fc1.weight.grad.dtype}')
    print(f'linear2 grad dtype{model.fc2.weight.grad.dtype}')


print(f' Time taken for forward pass: {benchmarking_script(config_GPT2_small, 0, 10,"forward")}')
print(f' Time taken for forward-backward pass: {benchmarking_script(config_GPT2_small, 0, 10,"forward_backward")}')
print(f' Time taken for training: {benchmarking_script(config_GPT2_small, 0, 10,"training")}')
#print(f' Time taken for forward pass: {benchmarking_script(config_GPT2_medium, 0, 10,"forward")}')
#print(f' Time taken for forward-backward pass: {benchmarking_script(config_GPT2_medium, 0, 10,"forward_backward")}')
#print(f' Time taken for training: {benchmarking_script(config_GPT2_medium, 0, 100,"training")}')
#print(f' Time taken for forward pass: {benchmarking_script(config_GPT2_medium, 10, 100,"forward")}')
#print(f' Time taken for forward-backward pass: {benchmarking_script(config_GPT2_medium, 10, 100,"forward_backward")}')
#print(f' Time taken for training: {benchmarking_script(config_GPT2_medium, 10, 100,"training")}')
#print(f' Time taken for forward pass: {benchmarking_script(config_GPT2_large, 10, 100,"forward")}')
#print(f' Time taken for forward-backward pass: {benchmarking_script(config_GPT2_large, 10, 100,"forward_backward")}')
#print(f' Time taken for training: {benchmarking_script(config_GPT2_large, 10, 100,"training")}')